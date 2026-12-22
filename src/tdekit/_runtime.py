"""Managed and standalone model handoff for the v1 runner.

Raw engine adapters accept native input without importing this profile.
Jobs cannot supply or replace a profile using JSON.
"""

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ase.data import atomic_numbers

from ._files import input_file, read_json, sha256


def _export_manifest(root, spec, sources, types):
    """Validate the opaque MACE export without importing any ML framework."""
    manifest_path = input_file(root, spec["manifest"])
    digest = sha256(manifest_path)
    sources["export_manifest"] = {"path": spec["manifest"], "sha256": digest}
    manifest = read_json(manifest_path, expected_sha256=digest)
    elements = manifest.get("elements")
    cutoff = manifest.get("cutoff_A")
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("kind") != "mace_potential" or manifest.get("interface") != spec["style"]
            or manifest.get("artifact_sha256") != sources["potential"]["sha256"]
            or input_file(manifest_path.parent, manifest.get("artifact")) != root / spec["path"]
            or not isinstance(elements, list)
            or not all(isinstance(el, str) and atomic_numbers.get(el) for el in elements)
            or len(elements) != len(set(elements)) or not set(types) <= set(elements)
            or manifest.get("accelerator") not in ("cpu", "kokkos")
            or manifest.get("dtype") not in ("float32", "float64")
            or not isinstance(manifest.get("head"), str) or not manifest["head"].strip()
            or not isinstance(manifest.get("model_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", manifest["model_sha256"])
            or type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff <= 0
            or not isinstance(manifest.get("evidence"), dict)
            or any(type(manifest.get(key)) is not bool
                   for key in ("md_validated", "irradiation_validated"))):
        raise ValueError("MACE manifest differs from the export contract")
    return manifest


def _mliap_pair(types):
    name = "model-mliap_lammps.pt"
    return name, [f"pair_style mliap unified {name} 0", "pair_coeff * * " + " ".join(types)]


@dataclass(frozen=True)
class ManagedRuntime:
    """Pinned site settings, independent of generic LAMMPS and GPUMD adapters."""

    style: str
    accelerator: str
    dtype: str
    arguments: tuple[str, ...]
    receipt_variable: str
    digest_variable: str

    def model_commands(self, root, spec, sources, types, command):
        """Check an opaque export and produce its model-specific pair commands."""
        manifest = _export_manifest(root, spec, sources, types)
        if (manifest["accelerator"] != self.accelerator or manifest["dtype"] != self.dtype
                or manifest["interface"] != self.style):
            raise ValueError("ML-IAP manifest differs from the managed handoff contract")

        # A trusted MPI launcher may precede this exact suffix. Reject long
        # aliases too, so that earlier flags cannot override the site settings.
        split = len(command) - len(self.arguments)
        overrides = {"-k", "-kokkos", "-sf", "-suffix", "-pk", "-package"}
        if (split < 1 or tuple(command[split:]) != self.arguments
                or overrides.intersection(command[:split])):
            raise ValueError("Expected the validated single-GPU Kokkos argument vector")
        return _mliap_pair(types)

    def authorize(self, job):
        """Authorization is external. A job or model manifest cannot grant it."""
        path = os.environ.get(self.receipt_variable)
        expected = os.environ.get(self.digest_variable)
        if not path and not expected:
            if job.config["potential"]["style"] == self.style:
                raise ValueError("ML-IAP execution requires a trusted site receipt")
            return {"md_validated": False, "irradiation_validated": False,
                    "exploratory": True, "validation_reason": "no_site_receipt"}
        if not path or not expected:
            raise ValueError("Trusted site receipt digest mismatch")
        trusted_path = Path(path)
        if (not trusted_path.is_absolute() or trusted_path.resolve() != trusted_path
                or job.input_root in trusted_path.parents):
            raise ValueError("Trusted receipt must be external and free of symlinks")
        receipt = read_json(trusted_path, expected_sha256=expected)
        if (type(receipt.get("schema_version")) is not int or receipt["schema_version"] != 1
                or receipt.get("kind") != "tde_validation"
                or receipt.get("input_sha256") != job.input_sha256
                or receipt.get("artifact_sha256") != job.sources["potential"]["sha256"]
                or receipt.get("execution_allowed") is not True
                or not isinstance(receipt.get("evidence"), dict) or not receipt["evidence"]
                or any(type(receipt.get(key)) is not bool
                       for key in ("md_validated", "irradiation_validated"))):
            raise ValueError("Site receipt does not authorize this job and potential")
        return {"md_validated": receipt["md_validated"],
                "irradiation_validated": receipt["irradiation_validated"],
                "exploratory": not receipt["irradiation_validated"],
                "validation_receipt_sha256": expected}


def _kokkos_arguments(gpus, *, mliap):
    args = ("-k", "on", "g", str(gpus), "-sf", "kk")
    return args + ("-pk", "kokkos", "newton", "on", "neigh", "half") if mliap else args


MANAGED_RUNTIME = ManagedRuntime(
    style="mliap",
    accelerator="kokkos",
    dtype="float64",
    arguments=_kokkos_arguments(1, mliap=True),
    receipt_variable="TDEKIT_TRUSTED_RECEIPT",
    digest_variable="TDEKIT_TRUSTED_SHA256",
)


def require_standalone():
    """Never substitute local trust for an active managed authorization."""
    if any(os.environ.get(key) for key in (MANAGED_RUNTIME.receipt_variable,
                                           MANAGED_RUNTIME.digest_variable)):
        raise ValueError("Standalone execution is unavailable in a managed receipt environment")


def authorize_standalone(job, trust_model_sha256):
    require_standalone()
    if job.config["potential"]["style"] in ("mliap", "libtorch"):
        if trust_model_sha256 != job.sources["potential"]["sha256"]:
            raise ValueError("A standalone MACE export requires an independent --trust-model-sha256")
    elif trust_model_sha256 is not None:
        raise ValueError("--trust-model-sha256 applies only to standalone MACE exports")
    return {"md_validated": False, "irradiation_validated": False,
            "exploratory": True, "validation_reason": "standalone"}


def standalone_model_commands(root, spec, sources, types, command):
    """Accept local MACE exports without applying a particular site's GPU count."""
    manifest = _export_manifest(root, spec, sources, types)
    mliap = spec["style"] == "mliap"
    kokkos = manifest["accelerator"] == "kokkos"
    if mliap and not kokkos:
        raise ValueError("ML-IAP exports require Kokkos ghost exchange")

    def values(*names):
        hits = [i for i, arg in enumerate(command) if arg in names]
        if len(hits) > 1:
            raise ValueError("Ambiguous Kokkos command options")
        return command[hits[0]+1:] if hits else []

    enable = values("-k", "-kokkos")
    suffix = values("-sf", "-suffix")
    package = values("-pk", "-package")
    if kokkos:
        if (len(enable) < 3 or enable[0] != "on" or enable[1] not in ("g", "gpus")
                or not re.fullmatch("[1-9][0-9]*", enable[2]) or suffix[:1] != ["kk"]):
            raise ValueError("Kokkos exports require -k on g <GPU count> -sf kk")
        if mliap and package[:5] != ["kokkos", "newton", "on", "neigh", "half"]:
            raise ValueError("ML-IAP requires -pk kokkos newton on neigh half")
    elif enable or suffix[:1] == ["kk"] or package[:1] == ["kokkos"]:
        raise ValueError("CPU export and Kokkos command do not match")
    if mliap:
        return _mliap_pair(types)
    name = "model-lammps.pt"
    return name, ["pair_style mace", f"pair_coeff * * {name} " + " ".join(types)]


def mace_potential(root, manifest, *, elements, artifact_sha256):
    """Build a v1 potential block from a relative export manifest, without ML imports.

    Supply the independently trusted export digest, not the training model hash.
    Preflight and execution still validate the actual job and its authorization.
    """
    spec, _ = _mace_export(root, manifest, elements, artifact_sha256)
    return spec


def _mace_export(root, manifest, elements, artifact_sha256):
    root = Path(root)
    path = input_file(root, manifest)
    data = read_json(path)
    artifact = input_file(path.parent, data.get("artifact"))
    if sha256(artifact) != artifact_sha256:
        raise ValueError("MACE artifact SHA-256 mismatch")
    types = sorted(set(elements))
    if not types or data.get("interface") not in ("mliap", "libtorch"):
        raise ValueError("Expected structure elements and a supported MACE interface")
    spec = {"style": data["interface"], "manifest": manifest,
            "path": artifact.relative_to(root).as_posix(), "type_map": types,
            "sha256": artifact_sha256}
    details = _export_manifest(root, spec, {"potential": spec}, types)
    if spec["style"] == "mliap" and details["accelerator"] != "kokkos":
        raise ValueError("ML-IAP exports require Kokkos ghost exchange")
    return spec, details


def standalone_mace(root, manifest, *, elements, artifact_sha256, executable="lmp", gpus=0):
    """Build v1 LAMMPS fields for a local MACE export. No launch or authorization.

    Give a single executable and the intended GPU count (zero for CPU LibTorch).
    Execution still requires explicit standalone mode and a trusted artifact hash.
    """
    require_standalone()
    command = [os.fspath(executable)]
    if type(gpus) is not int or gpus < 0:
        raise ValueError("Expected a nonnegative integer GPU count")
    spec, details = _mace_export(root, manifest, elements, artifact_sha256)
    if (details["accelerator"] == "kokkos") != (gpus > 0):
        raise ValueError("Kokkos requires a positive GPU count and CPU requires zero")
    if gpus:
        command.extend(_kokkos_arguments(gpus, mliap=spec["style"] == "mliap"))
    return {"engine": "lammps", "command": command, "potential": spec}
