"""Check, and optionally copy, the traditional SMAC maps used by the SMACSequence suites.

pysc2 loads traditional SMAC maps from ``$SC2PATH/Maps/SMAC_Maps``. The path is
resolved through ``drivers/continual/sc2_runtime.py``, i.e. the same runtime the
continual training driver pins as ``SC2PATH``, so maps are never installed into
one directory while training reads another.

The script only copies files that already exist in this repository's
``vendor/smacv2/.../SMAC_Maps`` directory. It never downloads or installs
StarCraft II, and it never overwrites an existing map file.

    python scripts/install_smac_sequence_maps.py            # report only
    python scripts/install_smac_sequence_maps.py --check    # report, exit 1 if a map is missing
    python scripts/install_smac_sequence_maps.py --apply    # copy the missing maps
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drivers/continual"))

import smac_sequence_maps  # noqa: E402
import sc2_runtime  # noqa: E402


def inventory(names=None):
    """Repository and installed-map inventory for the SMACSequence task maps."""
    names = list(names or smac_sequence_maps.all_tasks())
    runtime = sc2_runtime.runtime_report(names=names)
    missing = runtime["missing"]
    report = dict(sc2path=runtime["sc2path"], sc2path_exists=runtime["sc2path_exists"],
                  maps_dir=runtime["maps_dir"], maps_dir_exists=runtime["maps_dir_exists"],
                  repo_map_dir=str(sc2_runtime.REPO_MAP_DIR),
                  names=names, missing=missing,
                  repo_missing=sc2_runtime.missing_repo_maps(names),
                  maps={name: dict(runtime_maps=runtime["runtime_maps"][name],
                                   repo_maps=runtime["repo_maps"][name]) for name in names})
    return report


def install_missing(names=None, *, apply=False):
    """Copy missing maps from the repository into the resolved map directory.

    Existing files are never replaced, and a copy is only reported as installed
    when the destination hash matches the repository copy.
    """
    report = inventory(names)
    names = report["names"]
    if report["sc2path_exists"] is False:
        report["error"] = f"SC2 runtime not found at {report['sc2path']}; this script does not install StarCraft II"
        return report
    if not report["missing"]:
        report["copied"] = []
        return report
    if report["repo_missing"]:
        report["error"] = f"repository is missing map files: {report['repo_missing']}"
        return report
    report["copied"] = []
    if not apply:
        return report
    destination = Path(report["maps_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    for name in report["missing"]:
        source = sc2_runtime.repo_map_path(name)
        target = destination / f"{name}.SC2Map"
        if target.exists():
            # Race guard: another process (or a symlinked runtime) already has it.
            continue
        shutil.copy2(source, target)
        expected = sc2_runtime.file_sha256(source)
        actual = sc2_runtime.file_sha256(target) if target.is_file() else None
        if actual != expected:
            raise SystemExit(f"copy verification failed for {target}: {actual} != {expected}")
        report["copied"].append(name)
    report["missing"] = [name for name in names
                         if not (destination / f"{name}.SC2Map").is_file()]
    return report


def print_report(report):
    print(f"repository maps: {report['repo_map_dir']}")
    print(f"SC2PATH:         {report['sc2path']} (exists: {report['sc2path_exists']})")
    print(f"SMAC maps dir:   {report['maps_dir']} (exists: {report['maps_dir_exists']})")
    for name in report["names"]:
        installed = report["maps"][name]["runtime_maps"]["present"]
        repo = report["maps"][name]["repo_maps"]["present"]
        state = "installed" if installed else "MISSING"
        print(f"  {name:<14} repo={'yes' if repo else 'no ':<3} {state}")
    if report.get("copied"):
        print(f"copied: {', '.join(report['copied'])}")
    if report["missing"]:
        print(f"missing after run: {', '.join(report['missing'])}")
        print("run `python scripts/install_smac_sequence_maps.py --apply` to copy them from the repository")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="copy the missing map files")
    parser.add_argument("--check", action="store_true", help="exit non-zero when a map is missing")
    arguments = parser.parse_args()
    root = sc2_runtime.resolve_sc2path()
    if arguments.apply and not root.exists() and sc2_runtime.STATIC_SC2PATH.is_dir():
        root.mkdir(parents=True)
        for item in sc2_runtime.STATIC_SC2PATH.iterdir():
            if item.name not in ("Maps", "Replays"):
                (root / item.name).symlink_to(item.resolve())
        (root / "Replays").mkdir()
    report = install_missing(apply=arguments.apply)
    print_report(report)
    if report.get("error"):
        print(f"error: {report['error']}", file=sys.stderr)
        return 1
    if report["missing"] and (arguments.check or arguments.apply):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
