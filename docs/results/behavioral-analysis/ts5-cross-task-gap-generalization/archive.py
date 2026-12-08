"""Verify and register the finished offline experiment in the experiment branch."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
from statistics import mean
import subprocess

from analyze import BINS, SEEDS, TASKS, historical_module, json_write, read


ID = "ts5-cross-task-gap-generalization"
FILES = (
    "cross_task_agreement.csv", "gap_agreement_by_bin.csv", "task_agreement_matrix.csv",
    "per_episode.csv", "audit.json", "task_agreement_matrix.png", "gap_agreement.png",
    "unit_overlap_comparison.png",
)


def registered_entry(results_dir):
    catalog_path = results_dir / "catalog.json"
    catalog = read(catalog_path)
    entry, = [row for row in catalog["experiments"] if row["id"] == ID]
    return catalog_path, catalog, entry


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify(base, audit):
    if len(audit["models"]) != 10 or len(audit["datasets"]) != 5:
        raise ValueError("Expected ten experts and five datasets")
    counts = defaultdict(lambda: [0, 0])
    episodes = set()
    for row in read_csv(base / "per_episode.csv"):
        key = tuple(row[k] for k in ("source", "target", "training_seed", "gap_bin"))
        episode_id = (*key, row["rollout_seed"], row["episode"])
        if episode_id in episodes:
            raise ValueError(f"Duplicate episode-bin record: {episode_id}")
        episodes.add(episode_id)
        counts[key][0] += int(row["agreements"])
        counts[key][1] += int(row["legal_pairs"]) - int(row["target_ties"])
    observed = {(a, b, str(seed), label) for a in TASKS for b in TASKS if a != b
                for seed in SEEDS for label in BINS}
    if len(episodes) != 25600 or counts.keys() != observed:
        raise ValueError("Episode table coverage differs from the five-task design")

    rates = {}
    for row in read_csv(base / "cross_task_agreement.csv"):
        if row["seed"] == "mean":
            continue
        key = tuple(row[k] for k in ("source", "target", "seed", "gap_bin"))
        matches, total = counts[key]
        if (matches, total) != (int(row["agreements"]), int(row["eligible_pairs"])):
            raise ValueError(f"Episode counts disagree with the pair summary: {key}")
        if total and not math.isclose(100 * matches / total, float(row["agreement_pct"])):
            raise ValueError(f"Pair rate differs from its counts: {key}")
        if not total and row["agreement_pct"]:
            raise ValueError(f"Missing pair support should produce an empty rate: {key}")
        rates[key] = 100 * matches / total if total else None
    if rates.keys() != observed:
        raise ValueError("Pair table coverage differs from the five-task design")

    matrix = read_csv(base / "task_agreement_matrix.csv")
    for row in matrix:
        source = row["source"]
        for target in TASKS:
            if source == target:
                if row[target]:
                    raise ValueError("Task matrix diagonal must be empty")
                continue
            group = [[counts[source, target, str(seed), label] for label in BINS] for seed in SEEDS]
            seed_rates = [100 * sum(x for x, _ in bins) / sum(n for _, n in bins)
                          for bins in group if sum(n for _, n in bins)]
            if (seed_rates and not math.isclose(mean(seed_rates), float(row[target]))) or (
                    not seed_rates and row[target]):
                raise ValueError(f"Agreement matrix mismatch: {source} to {target}")

    for row in read_csv(base / "gap_agreement_by_bin.csv"):
        if (row["variant"], row["action_family"]) != ("primary", "all"):
            continue
        seed_names = tuple(map(str, SEEDS)) if row["seed"] == "mean" else (row["seed"],)
        rosters = audit["compatible_input"]["task_rosters"]
        label = row["gap_bin"]
        by_pair = []
        for source in TASKS:
            for target in TASKS:
                if source == target:
                    continue
                shared = any(a and b for a, b in zip(rosters[source]["ally"], rosters[target]["ally"]))
                if row["group"] != "all" and shared != (row["group"] == "overlap"):
                    continue
                if label == "high_minus_low":
                    bounds = [(rates[source, target, seed, BINS[0]], rates[source, target, seed, BINS[-1]])
                              for seed in seed_names]
                    seed_rates = [hi - lo for lo, hi in bounds if lo is not None and hi is not None]
                else:
                    seed_rates = [rate for seed in seed_names if (rate := rates[source, target, seed, label]) is not None]
                if seed_rates:
                    by_pair.append(mean(seed_rates))
        result = row["estimate_pct_or_pp"]
        if (by_pair and not math.isclose(mean(by_pair), float(result), abs_tol=1e-10)) or (not by_pair and result):
            raise ValueError(f"Macro-average differs from the episode data: {row}")


def archive(base):
    plan = read(base / "plan.json")
    history = historical_module(plan)
    audit = read(base / "audit.json")
    verify(base, audit)
    audit["checks"]["csv_counts_and_macro_averages_recomputed"] = True
    audit["output_sha256"] = {name: history.sha(base / name) for name in (*FILES, "README.md")
                              if name != "audit.json"}
    json_write(base / "audit.json", audit)
    repo = Path(plan["repo"])
    results = repo / "docs/results"
    output = results / "behavioral-analysis" / ID
    for name in (*FILES, "README.md"):
        shutil.copy2(base / name, output / name)

    catalog_path, catalog, entry = registered_entry(results)
    entry["status"] = "completed"
    entry["files"].update({Path(name).stem: str((output / name).relative_to(results))
                           for name in FILES if Path(name).suffix != ".png"})
    entry["files"].update({Path(name).stem + "_plot": str((output / name).relative_to(results))
                           for name in FILES if Path(name).suffix == ".png"})
    json_write(catalog_path, catalog)
    subprocess.run(["python3", "scripts/experiment_index.py", "build"], cwd=repo, check=True)
    subprocess.run(["python3", "scripts/experiment_index.py", "check"], cwd=repo, check=True)
    subprocess.run(["git", "diff", "--check"], cwd=repo, check=True)
    subprocess.run(["git", "add", "--", "docs/results", "docs/environments"], cwd=repo, check=True)
    staged = subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=repo, text=True)
    if staged.strip():
        subprocess.run(["git", "-c", "user.name=Codex", "-c", "user.email=codex@openai.com",
                        "commit", "-m", "Archive verified TS5 cross-task gap results"], cwd=repo, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    archive(parser.parse_args().base)
