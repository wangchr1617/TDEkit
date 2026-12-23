"""Inspect two mock LAMMPS setups from the TDEkit checkout. Never run either."""
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tdekit import inspect_job, standalone_mace


# --8<-- [start:compute]
def inspect(config):
    command = [sys.executable, "-m", "tdekit.cli", "--standalone", "--inspect",
               "--config", str(config)]
    result = json.loads(subprocess.check_output(command, text=True))
    assert result == inspect_job(config, standalone=True)
    assert result["n_planned"] == 1
    assert result["sample_times_fs"] == [0.0, 0.5, 1.0]
    print(result["config"]["potential"]["style"], result["sample_times_fs"])
# --8<-- [end:compute]


generate = run_path("examples/si_recoil_job.py")["generate"]
with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    inputs = root / "si"
    sw = root / "mock.sw"
    sw.write_bytes(b"dummy SW input")
    config = generate(inputs, "lammps", [sys.executable], sw, single=True)
    inspect(config)

    # Synthetic manifest and opaque bytes only for testing input handling.
    stub = b"dummy ML-IAP input"
    digest = sha256(stub).hexdigest()
    (inputs / "model.pt").write_bytes(stub)
    manifest = dict(schema_version=1, kind="mace_potential", interface="mliap",
                    model_sha256="1" * 64, artifact_sha256=digest,
                    artifact="model.pt", head="default", elements=["Si"],
                    cutoff_A=6.0, accelerator="kokkos", dtype="float64",
                    md_validated=False, irradiation_validated=False, evidence={})
    (inputs / "export_manifest.json").write_text(json.dumps(manifest))
    job = json.loads(config.read_text())
    job.update(standalone_mace(inputs, "export_manifest.json", elements=["Si"],
                               artifact_sha256=digest, executable=sys.executable, gpus=1))
    config.write_text(json.dumps(job))
    inspect(config)
