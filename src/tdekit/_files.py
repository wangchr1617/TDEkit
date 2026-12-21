"""Strict relative paths, finite JSON, file digests and durable receipts."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from ._execution import regular_file


def input_file(root: Path, relative: str) -> Path:
    if (not isinstance(relative, str) or "\\" in relative or ":" in relative
            or any(part in {"", ".", ".."} for part in relative.split("/"))):
        raise ValueError(f"Invalid relative file path: {relative!r}")
    current = root
    for part in relative.split("/"):
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink in file path: {relative!r}")
    return regular_file(current)


def sha256(path):
    digest = hashlib.sha256()
    with regular_file(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def fingerprint(data):
    return hashlib.sha256(encode(data)).hexdigest()


def _unique(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def read_json(path, *, expected_sha256=None):
    raw = regular_file(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Trusted site receipt digest mismatch")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    encode(obj)  # Reject NaN, infinities and overflowing exponents anywhere.
    return obj


def atomic_json(path, data):
    payload = encode(data) + b"\n"
    if path.exists() or path.is_symlink():
        regular_file(path)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)
