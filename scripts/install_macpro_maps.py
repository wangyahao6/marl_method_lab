"""Install the four MACPro-only SMAC maps into the SC2 runtime (run on the SC2 host).

pysc2 resolves traditional SMAC maps under ``$SC2PATH/Maps/SMAC_Maps``. The
repository ships them under ``vendor/smacv2/smacv2/env/starcraft2/maps/SMAC_Maps``;
this helper copies only the files that are missing and never overwrites an
existing map.

    python scripts/install_macpro_maps.py            # print what would be copied
    python scripts/install_macpro_maps.py --apply    # copy the missing files
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_NAMES = ("13m", "4m", "2s1z_vs_3z", "2s2z_vs_4s")
SOURCE = ROOT / "vendor/smacv2/smacv2/env/starcraft2/maps/SMAC_Maps"


def target_directory():
    candidates = []
    if os.environ.get("SC2PATH"):
        candidates.append(Path(os.environ["SC2PATH"]))
    candidates.append(ROOT / "runtime/SMACv2StarCraftII")
    for candidate in candidates:
        if (candidate / "Maps").is_dir():
            return candidate / "Maps" / "SMAC_Maps"
    return candidates[-1] / "Maps" / "SMAC_Maps"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="copy the missing map files")
    arguments = parser.parse_args()
    destination = target_directory()
    print(f"source:      {SOURCE}")
    print(f"destination: {destination}")
    missing, present = [], []
    for name in MAP_NAMES:
        source = SOURCE / f"{name}.SC2Map"
        target = destination / f"{name}.SC2Map"
        if not source.is_file():
            raise SystemExit(f"repository map file is missing: {source}")
        (present if target.is_file() else missing).append(name)
    print(f"present: {present or 'none'}")
    print(f"missing: {missing or 'none'}")
    if not arguments.apply:
        print("dry run only; pass --apply to copy the missing files")
        return 0
    destination.mkdir(parents=True, exist_ok=True)
    for name in missing:
        source = SOURCE / f"{name}.SC2Map"
        target = destination / f"{name}.SC2Map"
        if target.exists() and target.samefile(source):
            continue
        if target.exists():
            print(f"refusing to overwrite existing map: {target}")
            continue
        shutil.copy2(source, target)
        print(f"copied {source.name} -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())