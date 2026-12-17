"""Legacy JSON writers and learner/runner statistics logging."""
import json


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def append(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')


def attach_legacy_metrics(logger, out):
    original_log = logger.log_stat

    def log(key, value, t, **kwargs):
        append(out / 'metrics.jsonl', dict(key=key, value=float(value), t_env=int(t)))
        original_log(key, value, t, **kwargs)

    logger.log_stat = log


def log_preference(out, metrics, name, row, learner_update, *, method, histogram=False):
    row["learner_update"] = learner_update
    if histogram:
        counts = {}
        for historical in row["historical_tasks"]:
            for key, value in historical["effective_k_histogram"].items():
                counts[key] = counts.get(key, 0) + value
        row["effective_k_histogram"] = counts
    append(out / f"{name}_updates.jsonl", row)
    if method == "action_set_preference":
        append(out / "action_set_updates.jsonl", row)
    metrics.preference(row, event="preference_update")


def log_validation(out, result, **metadata):
    append(out / "reference_validation.jsonl", dict(
        **metadata, **result, interaction_steps=sum(ep["length"] for ep in result["outcomes"])))
    return result["win_rate"]
