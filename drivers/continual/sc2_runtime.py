"""Single StarCraft II runtime and SMAC map-directory resolver for continual runs.

The continual drivers pin ``SC2PATH`` to the project's existing SMACv2 runtime
(see ``drivers/continual/train.py``), so MACPro Marines/SZ experiments must use
that same installation and its ``Maps/SMAC_Maps`` directory. Helper scripts
(install/check/smoke) resolve the path through this module instead of keeping
their own defaults, so a map cannot be installed into one directory while the
trainer loads it from another.

Nothing here downloads or installs StarCraft II, and no path is created
implicitly; a missing runtime is reported, not repaired.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Existing continual-experiment runtime (the value train.py pins as SC2PATH).
CONTINUAL_SC2PATH = ROOT / "runtime" / "SMACv2StarCraftII"
# Static ``--suite smac`` runs keep the runtime default of scripts/run.py.
STATIC_SC2PATH = ROOT / "runtime" / "StarCraftII"

MAP_SUBDIR = Path("Maps") / "SMAC_Maps"
REPO_MAP_DIR = ROOT / "vendor/smacv2/smacv2/env/starcraft2/maps/SMAC_Maps"


def resolve_sc2path(explicit=None):
    """Absolute SC2 root used by continual (SMACv2 and MACPro) training.

    The path is returned as configured (symlinks kept) so the printed value
    matches what ``SC2PATH`` carries; comparisons may resolve it separately.
    """
    path = Path(explicit) if explicit is not None else CONTINUAL_SC2PATH
    return path.expanduser().absolute()


def maps_directory(sc2path=None):
    """Directory pysc2 reads traditional SMAC maps from (``$SC2PATH/Maps/SMAC_Maps``)."""
    return resolve_sc2path(sc2path) / MAP_SUBDIR


def map_path(map_name, sc2path=None):
    return maps_directory(sc2path) / f"{map_name}.SC2Map"


def repo_map_path(map_name):
    return REPO_MAP_DIR / f"{map_name}.SC2Map"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_maps(names, directory):
    """Inventory of ``<directory>/<name>.SC2Map`` files, with hashes when present."""
    directory = Path(directory)
    rows = {}
    for name in names:
        path = directory / f"{name}.SC2Map"
        rows[name] = dict(path=str(path), present=path.is_file(),
                          sha256=file_sha256(path) if path.is_file() else None)
    return rows


def runtime_report(names=(), sc2path=None):
    """Resolved runtime, map directory and per-map presence for logs and checks."""
    root = resolve_sc2path(sc2path)
    maps = root / MAP_SUBDIR
    return dict(
        sc2path=str(root),
        sc2path_exists=root.is_dir(),
        maps_dir=str(maps),
        maps_dir_exists=maps.is_dir(),
        repo_map_dir=str(REPO_MAP_DIR),
        repo_maps=describe_maps(names, REPO_MAP_DIR),
        runtime_maps=describe_maps(names, maps),
        missing=[name for name, row in describe_maps(names, maps).items() if not row["present"]],
    )


def missing_repo_maps(names):
    return [name for name in names if not repo_map_path(name).is_file()]