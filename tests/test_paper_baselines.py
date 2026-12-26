"""CPU integration checks with scripted SMAC episodes and short LBF test fixtures."""
import json

import pytest
import torch as th

from test_macpro_method import (_make_args, _make_episode, _make_scheme, _DummyLogger,
                                BasicMAC, QLearner, build_continual_method, MultiHeadEvalAgent)
from components.episode_buffer import ReplayBuffer
from continual_methods.macpro import _feature_parameters, _head_state, pack_probing_episode
from continual_methods import routing


def fixture(pin, n):
    sizes = (n, 6+n, 11+9*(2*n-1), n*(21+n)) if pin else (5, 11, 92, 130)
    args = _make_args(*sizes)
    args.rnn_hidden_dim = 64
    args.mixing_embed_dim = 32
    args.mixer = "qmix_macpro_attn" if pin else "qmix"
    if pin:
        vars(args).update(agent="pin", pin_entity_width=9, pin_own_width=11, pin_minimal=True,
                          obs_agent_id=False, macpro_ally_width=8, entity_embed_dim=64, attn_embed_dim=8)
    scheme, groups, prep = _make_scheme(*sizes)
    batch = _make_episode(scheme, groups, prep)
    buffer = ReplayBuffer(scheme, groups, 2, 6, preprocess=prep, device="cpu")
    buffer.insert_episode_batch(batch)
    return args, buffer, batch


@pytest.mark.parametrize("pin", [False, True])
@pytest.mark.parametrize("name", ["macpro", "ewc", "agem", "gac"])
def test_memory_on_paper_mixer(pin, name, tmp_path):
    args, buffer, batch = fixture(pin, 7)
    mac = BasicMAC(buffer.scheme, buffer.groups, args)
    learner = QLearner(mac, buffer.scheme, _DummyLogger(), args)
    config = dict(name=name)
    if name == "macpro":
        config.update(enc_depth=1, probing_batch_size=2)
    method = build_continual_method(config, args, scheme=buffer.scheme, groups=buffer.groups)
    learner.continual_method = method
    method.on_task_start(learner, "A", 0)
    method.on_episode_end(learner, batch, 1)
    method.on_task_end(learner, "A", 0, buffer)
    method.on_task_start(learner, "B", 1)
    _, _, new = fixture(pin, 3)
    if name == "agem":
        ref, counts, _ = method.reference_gradient(learner)
        assert counts["A"] > 0
        assert any(g.abs().sum() > 0 for g in ref[len(list(mac.parameters())):])
    if name == "macpro":
        assert not method.task2center_z
        old, recent = map(pack_probing_episode, (batch, new))
        method.train_probing({"A": [old, recent], "B": [recent, recent]})
        assert method._encode_individual_mu(new).shape == (new["obs"].size(2), method.z_dim)
        th.save(method.state_dict(), tmp_path / "continual_method.th")
        args.seed = 0
        restored = routing.restore(dict(continual_method=config), args, tmp_path)
        assert set(restored.task2head) == {"A"}
    assert method.regularization_loss(learner) is not None or name == "agem"
    learner.train(new, 10, 1)
    assert all(th.isfinite(p).all() for p in learner.params)


def test_pin_mixed_heads_preserve_attack_and_action_branches():
    args, buffer, batch = fixture(True, 3)
    agent = BasicMAC(buffer.scheme, buffer.groups, args).agent
    assert all(k.startswith("feature_layer.") for k, _ in _feature_parameters(agent))
    inputs = batch["obs"][:, 0].flatten(0, 1), batch["actions_onehot"][:, 0].flatten(0, 1)
    hidden = agent.init_hidden().expand(3, -1)
    old = _head_state(agent)
    qa, _ = agent(inputs, hidden)
    with th.no_grad():
        for p in agent.head.parameters():
            p.add_(0.1)
    qb, _ = agent(inputs, hidden)
    multi = MultiHeadEvalAgent(agent, {"A": old, "B": _head_state(agent)}, ["A", "B", "A"])
    q, _ = multi(inputs, hidden)
    th.testing.assert_close(q, th.stack((qa[0], qb[1], qa[2])))


@pytest.mark.parametrize("name", ["ft", "er", "value_cloning", "macpro", "gac", "agem", "ewc"])
def test_pin_driver_native_shapes(name, tmp_path, monkeypatch):
    from test_smac_sequence_driver import FakeSMACSequenceEnv, driver, protocol_steps

    class Native(FakeSMACSequenceEnv):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            n, e = self.n_agents, self.n_enemies
            self.max_actions = self.n_actions
            self.obs_dim = 5 + 5 * (n + e - 1)
            self.state_dim = 4*n + 3*e + n*(6+e)

        def layout(self):
            return dict(super().layout(), architecture="pin")

    original = driver.config

    def small(*args):
        return dict(original(*args), batch_size=2, use_cuda=False, device="cpu")

    from runners import episode_runner
    monkeypatch.setitem(episode_runner.env_REGISTRY, "smac_sequence", Native)
    monkeypatch.setattr(driver, "config", small)
    monkeypatch.setattr(driver, "log_runtime", lambda p: dict(parameters=[], missing=[], sc2path="", maps_dir=""))
    proto = dict(protocol_steps(24), algorithm="qmix_macpro_attn", architecture="pin",
                 pin_minimal=True, method="baseline", replay_on_switch="er" if name == "er" else "ft")
    proto["evaluation"]["interval"] = 12
    if name == "value_cloning":
        proto.update(method=name, value_cloning={"weight": 1.0})
        proto["action_set"].update(episode_selection="td_top_return", td_return_window=10,
                                   batch_episodes_per_task=1)
    elif name not in ("ft", "er"):
        proto["continual_method"] = dict(name=name)
        if name == "macpro":
            proto["continual_method"].update(enc_depth=1, probing_batch_size=2, probe_nepisode=2,
                                             identify_episodes=1, update_probing_interval=1,
                                             identify_radius_scale=1e-9)
    driver.train_sequence(proto, 11, tmp_path)
    driver.evaluate_final(tmp_path, proto, tmp_path, 1)
    rows = json.loads((tmp_path / "result.json").read_text())["tasks"]
    assert list(sorted(rows)) == sorted(proto["tasks"])
    events = [json.loads(line) for line in (tmp_path / "evaluations.jsonl").read_text().splitlines()]
    assert any(r["label"] == "periodic_seen" for r in events)
    if name == "macpro":
        assert [len(rows[t]["macpro_pred_tasks"]) for t in proto["tasks"]] == [5, 13]
        assert all(r["macpro_eval_mode"] == "ctde" for r in rows.values())


@pytest.mark.parametrize("name", ["ft", "er", "value_cloning", "macpro", "gac", "agem", "ewc"])
@pytest.mark.parametrize("group", ["lbf", "ts5"])
def test_standard_qmix_drivers(group, name, tmp_path, monkeypatch):
    from scripts.paper_baseline import resolve
    from test_value_cloning import _ensure_offline_sc2_stubs
    th.set_num_threads(1)
    raw = resolve(group, name)
    raw.update(method="value_cloning" if name == "value_cloning" else "baseline", algorithm="qmix")
    raw["evaluation"].update(interval=12, seeds=[91101], episodes_per_seed=1)
    if name == "macpro":
        raw["continual_method"].update(enc_depth=1, probing_batch_size=2, probe_nepisode=2,
                                      identify_episodes=1, update_probing_interval=1,
                                      identify_radius_scale=1e-9)
    if group == "ts5":
        _ensure_offline_sc2_stubs()
        from test_action_set_preference import ScriptedProtoss, driver
        from action_set_protocol import validate

        class Fixed(ScriptedProtoss):
            def set_task(self, task):
                self.task = ord(task) - ord("A") + 1

        from runners import episode_runner
        monkeypatch.setitem(episode_runner.env_REGISTRY, "action_set_protoss", Fixed)
        for stage in raw["stages"]:
            stage["steps"] = 24
        raw["evaluation"].update(focus_seeds=[92101], focus_episodes_per_seed=1)
        raw = validate(raw, "qmix", raw["method"])
    else:
        import lbf_train as driver
        from src.envs.lbf import LBF
        from runners import episode_runner
        monkeypatch.setitem(episode_runner.env_REGISTRY, "lbf", LBF)
        raw["stages"] = [dict(task=t, steps=75) for t in ("topright", "right")]
        raw["evaluation"].update(interval=50)
    original = driver.config

    def small(*args):
        return dict(original(*args), batch_size=2, buffer_size=16, use_cuda=False, device="cpu")

    monkeypatch.setattr(driver, "config", small)
    if group == "ts5":
        driver.train_sequence(raw, 11, tmp_path)
        driver.evaluate_final(tmp_path, tmp_path, 1, raw)
        rows = json.loads((tmp_path / "results.json").read_text())["tasks"]
    else:
        driver.train(raw, 11, tmp_path)
        driver.evaluate_final(tmp_path, raw, tmp_path, 1)
        rows = list(json.loads((tmp_path / "result.json").read_text())["tasks"].values())
    assert len(rows) == len(raw["stages"])
    if name == "macpro":
        assert all(r["macpro_eval_mode"] == "ctde" for r in rows)
        assert all(r["macpro_probe_steps"] > 0 and r["episodes"] == 1 for r in rows)


def test_er_history_uses_both_macpro_mixers():
    from smac_sequence_replay import SMACSequenceReplay
    args, buffer, _ = fixture(True, 7)
    mac = BasicMAC(buffer.scheme, buffer.groups, args)
    learner = QLearner(mac, buffer.scheme, _DummyLogger(), args)
    memory = SMACSequenceReplay(32)
    memory.finish("A", buffer)
    calls = []
    for mixer in (learner.mixer, learner.target_mixer):
        mixer.register_forward_hook(lambda module, inputs, output: calls.append(module))
    (error, count), _ = memory.reference_terms(learner, "B", 2)
    assert calls == [learner.mixer, learner.target_mixer]
    (error / count).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in learner.mixer.parameters())
    assert all(p.grad is None for p in learner.target_mixer.parameters())
