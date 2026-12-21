"""Argument-vector execution and exclusive staging shared by the MD adapters."""

import hashlib
import os
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

PathLike = Union[str, os.PathLike]
Command = Union[PathLike, Sequence[str]]
ExtraFiles = Optional[Mapping[str, PathLike]]

# Protect generated inputs, logs, trajectories and completion evidence, even
# on a case-insensitive filesystem. Copies are always made with exclusive create.
_RESERVED = {
    "in.lammps", "model.data", "lammps.out", "log.lammps", "trajectory.dump",
    "run.in", "model.xyz", "nep.txt", "gpumd.out", "dump.xyz", "restart.xyz",
    "thermo.out", "recoil.inp", "tdekit-state.inc", "cp2k.out", "recoil.json",
    "reference.xyz", "occupancy.xyz", "occupancy.json", "endpoint.json",
    "record.json", "final_defect_summary.txt", "defect_evolution_history.txt",
}


def resolve_executable(executable: PathLike) -> str:
    """Resolve argv[0] before chdir, keeping launcher / virtualenv symlinks."""
    resolved = shutil.which(os.fspath(executable))
    if resolved is None:
        raise FileNotFoundError(f"Executable not found: {executable}")
    return os.path.abspath(resolved)


def resolve_command(executable: Command) -> list[str]:
    if isinstance(executable, (str, os.PathLike)):
        executable = [os.fspath(executable)]
    if (not isinstance(executable, Sequence) or not executable
            or any(not isinstance(arg, str) or not arg.strip() or "\0" in arg
                   or "\n" in arg or "\r" in arg for arg in executable)):
        raise ValueError("Expected a non-empty command argument sequence")
    return [resolve_executable(executable[0]), *executable[1:]]


def regular_file(path: Path) -> Path:
    meta = path.lstat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
        raise ValueError(f"Expected a regular, unlinked input or artifact: {path}")
    return path


@dataclass(frozen=True)
class _Source:
    path: Path
    identity: tuple


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_nlink, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns)


def staging_source(path: Path, *, input_policy: str) -> _Source:
    """Pin a trusted shared file, or require a managed single-link input."""
    if input_policy == "trusted":
        path = path.resolve(strict=True)
    elif input_policy != "managed":
        raise ValueError("input_policy must be 'trusted' or 'managed'")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or (input_policy == "managed" and info.st_nlink != 1):
        raise ValueError(f"Invalid {input_policy} staged input: {path}")
    return _Source(path, _identity(info))


def validate_extra_files(extra_files: ExtraFiles, *, input_policy="managed") -> dict[str, _Source]:
    if input_policy not in ("managed", "trusted"):
        raise ValueError("input_policy must be 'trusted' or 'managed'")
    if extra_files is None:
        return {}
    if not isinstance(extra_files, Mapping):
        raise ValueError("extra_files maps destination filenames to source paths")
    files = {}
    names = _RESERVED.copy()
    for name, source in extra_files.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", name)
                or name.casefold() in names):
            raise ValueError(f"Unsafe, duplicate or reserved staged filename: {name!r}")
        names.add(name.casefold())
        files[name] = staging_source(Path(source), input_policy=input_policy)
    return files


def stage_files(directory: Path, files: Mapping[str, _Source], *, expected_sha256=None) -> None:
    """Copy validated source bytes without following or creating links."""
    if expected_sha256 is not None and set(expected_sha256) != set(files):
        raise ValueError("Unexpected set of staged inputs")
    for name, source in files.items():
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(source.path, flags), "rb") as src:
            info = os.fstat(src.fileno())
            if not stat.S_ISREG(info.st_mode) or _identity(info) != source.identity:
                raise ValueError(f"Staged input changed before copy: {source.path}")
            with (directory / name).open("xb") as dest:
                digest = hashlib.sha256()
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    digest.update(block)
                    dest.write(block)
                if dest.tell() != info.st_size or _identity(os.fstat(src.fileno())) != source.identity:
                    raise ValueError(f"Staged input changed during copy: {source.path}")
            if expected_sha256 is not None and digest.hexdigest() != expected_sha256[name]:
                raise ValueError(f"Staged file digest mismatch before launch: {name}")
