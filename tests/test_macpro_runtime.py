"""Offline checks for the MACPro SC2 runtime, map resources and environment parameters.

No StarCraft II is started here. The checks cover the shared SC2PATH resolver,
the repository/installation map inventory, the installation copy rules and the
final environment-parameter table.
"""
import ast
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "drivers/continual"))

import macpro_maps  # noqa: E402
import sc2_runtime  # noqa: E402


def load_installer():
    script = ROOT / "scripts/install_macpro_maps.py"
    spec = importlib.util.spec_from_file_location("install_macpro_maps", script)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", [str(script.parent), *sys.path]):
        spec.loader.exec_module(module)
    return module


def load_vendored_registry():
    source = (ROOT / "vendor/smacv2/smacv2/env/starcraft2/maps/smac_maps.py").read_text()
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "map_param_registry"):
            return ast.literal_eval(node.value)
    raise AssertionError("map_param_registry not found")


class Sc2RuntimeTest(unittest.TestCase):
    def test_default_runtime_is_the_existing_continual_runtime(self):
        resolved = sc2_runtime.resolve_sc2path()
        self.assertEqual(resolved, sc2_runtime.CONTINUAL_SC2PATH)
        self.assertEqual(resolved.name, "SMACv2StarCraftII")
        self.assertEqual(sc2_runtime.maps_directory(), resolved / "Maps" / "SMAC_Maps")
        self.assertEqual(sc2_runtime.maps_directory(), sc2_runtime.resolve_sc2path() / "Maps" / "SMAC_Maps")
        # The static SMAC suite keeps its own runtime and is not silently reused.
        self.assertNotEqual(sc2_runtime.STATIC_SC2PATH, sc2_runtime.CONTINUAL_SC2PATH)

    def test_continual_driver_pins_the_same_runtime(self):
        source = (ROOT / "drivers/continual/train.py").read_text()
        self.assertIn("from sc2_runtime import CONTINUAL_SC2PATH", source)
        self.assertNotIn("runtime/SMACv2StarCraftII", source)

    def test_repository_ships_all_eight_task_maps(self):
        names = macpro_maps.all_tasks()
        self.assertEqual(len(names), 8)
        for name in names:
            path = sc2_runtime.repo_map_path(name)
            self.assertTrue(path.is_file(), f"repository map missing: {path}")
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(len(sc2_runtime.file_sha256(path)), 64)

    def test_map_check_uses_the_resolved_directory(self):
        try:
            from macpro_environment import _check_map_file
        except ImportError as error:  # StarCraft II/pysc2 is not available offline
            self.skipTest(f"environment import needs the SC2 runtime: {error}")

        temporary = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temporary, True)
        maps = temporary / "Maps" / "SMAC_Maps"
        maps.mkdir(parents=True)
        with patch.object(sc2_runtime, "CONTINUAL_SC2PATH", temporary):
            with self.assertRaises(FileNotFoundError) as raised:
                _check_map_file("13m")
            self.assertIn("install_macpro_maps.py --apply", str(raised.exception))
            shutil.copy2(sc2_runtime.repo_map_path("13m"), maps / "13m.SC2Map")
            self.assertEqual(_check_map_file("13m"), maps / "13m.SC2Map")


class MapInstallTest(unittest.TestCase):
    def setUp(self):
        self.installer = load_installer()
        self.temporary = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temporary, True)
        self.runtime = self.temporary / "runtime" / "SMACv2StarCraftII"
        self.patch = patch.object(sc2_runtime, "CONTINUAL_SC2PATH", self.runtime)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_report_lists_repository_and_installed_state(self):
        report = self.installer.inventory()
        self.assertEqual(len(report["names"]), 8)
        self.assertTrue(all(row["repo_maps"]["present"] for row in report["maps"].values()))
        self.assertEqual(sorted(report["missing"]), sorted(macpro_maps.all_tasks()))
        self.assertFalse(report["sc2path_exists"])

    def test_install_copies_only_missing_maps_and_never_overwrites(self):
        maps = self.runtime / "Maps" / "SMAC_Maps"
        maps.mkdir(parents=True)
        existing = maps / "8m_vs_9m.SC2Map"
        existing.write_bytes(b"local map, keep me")
        report = self.installer.install_missing(apply=True)
        self.assertEqual(sorted(report["copied"]), sorted(set(macpro_maps.all_tasks()) - {"8m_vs_9m"}))
        self.assertEqual(report["missing"], [])
        self.assertEqual(existing.read_bytes(), b"local map, keep me")
        for name in macpro_maps.all_tasks():
            if name == "8m_vs_9m":
                continue
            installed = maps / f"{name}.SC2Map"
            self.assertEqual(sc2_runtime.file_sha256(installed),
                             sc2_runtime.file_sha256(sc2_runtime.repo_map_path(name)))
        # A second run has nothing to copy.
        self.assertEqual(self.installer.install_missing(apply=True)["copied"], [])

    def test_missing_runtime_is_reported_not_created(self):
        report = self.installer.install_missing(apply=True)
        self.assertIn("does not install StarCraft II", report["error"])
        self.assertFalse(self.runtime.exists())


class CompositionCheckTest(unittest.TestCase):
    """The runtime composition check can be exercised without StarCraft II."""

    def load_checker(self):
        script = ROOT / "scripts/macpro_env_check.py"
        spec = importlib.util.spec_from_file_location("macpro_env_check", script)
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(script.parent), str(ROOT / "drivers/continual"), *sys.path]):
            spec.loader.exec_module(module)
        return module

    @staticmethod
    def fake_env(ally_types, enemy_types, *, marine=None, stalker=None, zealot=None):
        from types import SimpleNamespace

        def units(types):
            return {index: SimpleNamespace(unit_type=unit_type)
                    for index, unit_type in enumerate(types)}
        return SimpleNamespace(env=SimpleNamespace(
            agents=units(ally_types), enemies=units(enemy_types),
            marine_id=marine, stalker_id=stalker, zealot_id=zealot))

    def test_expected_compositions_are_verified(self):
        checker = self.load_checker()
        env = self.fake_env([1970, 1970, 1971], [73, 73, 73], stalker=1970, zealot=1971)
        checker.check_composition(env, "2s1z_vs_3z")  # matches the map-name composition
        wrong = self.fake_env([1971, 1971, 1971], [74, 74, 74], stalker=1970, zealot=1971)
        with self.assertRaises(AssertionError):
            checker.check_composition(wrong, "2s1z_vs_3z")
        marines = self.fake_env([1970] * 13, [48] * 13, marine=1970)
        checker.check_composition(marines, "13m")
        with self.assertRaises(AssertionError):
            checker.check_composition(self.fake_env([1970] * 12, [48] * 13, marine=1970), "13m")

    def test_unknown_unit_names_are_rejected(self):
        checker = self.load_checker()
        env = self.fake_env([74], [73], stalker=74, zealot=73)
        with self.assertRaises(AssertionError):
            checker.check_composition(env, "13m")  # map has no marine id


class EnvironmentParameterTest(unittest.TestCase):
    def test_episode_limits_prefer_existing_project_configuration(self):
        expected = {"5m_vs_6m": (70, "vendored_smacv2"),
                    "13m": (150, "macpro_registry"),
                    "4m": (70, "macpro_registry"),
                    "8m_vs_9m": (120, "vendored_smacv2"),
                    "2s1z_vs_3z": (100, "macpro_registry"),
                    "2s3z": (120, "vendored_smacv2"),
                    "3s5z": (150, "vendored_smacv2"),
                    "2s2z_vs_4s": (100, "macpro_registry")}
        for name, (limit, source) in expected.items():
            info = macpro_maps.map_info(name)
            self.assertEqual((info["limit"], info["limit_source"]), (limit, source), name)

    def test_limits_match_the_vendored_registry_where_that_is_the_source(self):
        registry = load_vendored_registry()
        for name in macpro_maps.all_tasks():
            info = macpro_maps.map_info(name)
            registered = registry[name]
            self.assertEqual((info["n_agents"], info["n_enemies"], info["a_race"], info["b_race"],
                              info["unit_type_bits"], info["map_type"]),
                             (registered["n_agents"], registered["n_enemies"], registered["a_race"],
                              registered["b_race"], registered["unit_type_bits"], registered["map_type"]),
                             name)
            if info["limit_source"] == "vendored_smacv2":
                self.assertEqual(info["limit"], registered["limit"], name)

    def test_environment_defaults_match_project_sc2_config(self):
        import yaml
        project = yaml.safe_load((ROOT / "src/config/envs/sc2.yaml").read_text())["env_args"]
        for key in macpro_maps.PROJECT_SC2_KEYS:
            if key == "seed":
                continue
            self.assertIn(key, macpro_maps.SMAC_ENV_ARGS, key)
            self.assertEqual(macpro_maps.SMAC_ENV_ARGS[key], project[key], key)
        self.assertEqual(macpro_maps.SMAC_ENV_ARGS["game_version"], "4.10")
        self.assertEqual(macpro_maps.SMAC_ENV_ARGS["capability_config"], {})
        self.assertFalse(macpro_maps.SMAC_ENV_ARGS["use_unit_ranges"])
        self.assertTrue(macpro_maps.SMAC_ENV_ARGS["action_mask"])

    def test_parameter_table_matches_rosters_and_composition(self):
        rows = macpro_maps.parameter_table()
        self.assertEqual(len(rows), 8)
        tasks = [row["task"] for row in rows]
        self.assertEqual(tasks, macpro_maps.all_tasks())
        for row in rows:
            composition = row["composition"]
            self.assertEqual(sum(composition["ally"].values()), row["n_agents"], row["task"])
            self.assertEqual(sum(composition["enemy"].values()), row["n_enemies"], row["task"])
            self.assertIn(row["limit_source"], ("vendored_smacv2", "macpro_registry"))
            self.assertEqual((row["difficulty"], row["step_mul"], row["game_version"]), ("7", 8, "4.10"))
        marines = macpro_maps.group_sizes(macpro_maps.sequence("marines"))
        sz = macpro_maps.group_sizes(macpro_maps.sequence("sz"))
        self.assertEqual((marines["max_agents"], marines["max_enemies"], marines["n_actions"]), (13, 13, 19))
        self.assertEqual((sz["max_agents"], sz["max_enemies"], sz["n_actions"]), (8, 8, 14))


if __name__ == "__main__":
    unittest.main()