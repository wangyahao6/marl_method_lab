"""Compress closed training logs and read either storage format."""
import gzip
import hashlib
import logging
import os
from pathlib import Path
import tempfile


def stored_path(path):
    path = Path(path)
    if path.is_file():
        return path
    return path.with_name(path.name + ".gz")


def open_log(path):
    source = stored_path(path)
    if source.suffix == ".gz":
        return gzip.open(source, "rt", encoding="utf-8")
    return source.open(encoding="utf-8")


def compress_log(path):
    target = path.with_name(path.name + ".gz")
    original = path.stat()
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        with path.open("rb") as src, gzip.GzipFile(fileobj=temp, mode="wb", compresslevel=1) as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
                dst.write(chunk)
        temp.flush()
        os.fsync(temp.fileno())
        restored = hashlib.sha256()
        with gzip.open(temp.name, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                restored.update(chunk)
        if digest.digest() != restored.digest() or path.stat().st_ctime_ns != original.st_ctime_ns:
            raise OSError("verification failed or source changed")
        os.chmod(temp.name, original.st_mode & 0o777)
        os.link(temp.name, target)
        path.unlink()


def archive_logs(out):
    for path in out.glob("*.jsonl"):
        if path.name != "experiment_metrics.jsonl" and not path.name.endswith("_updates.jsonl"):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        try:
            compress_log(path)
        except Exception:
            logging.exception("Could not archive %s; retaining original", path)
