"""Stage one existing CP2K single point for review. No calculation is run."""

import argparse
from hashlib import sha256
from pathlib import Path

from ase.io import read
from tdekit.cp2k_labels import read_cp2k_label
from tdekit.nep_dataset import DatasetFrame, write_nep_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="directory containing structure, log and exit status")
    parser.add_argument("output", type=Path, help="new dataset directory")
    parser.add_argument("--source-group", required=True, help="shared parent trajectory or seed")
    args = parser.parse_args()
    structure = args.case / "frozen_structure.xyz"
    atoms, = read(structure, index=":", format="extxyz")
    log = (args.case / "output.log").read_bytes()
    status = int((args.case / "exit_code").read_text())
    label = read_cp2k_label(log.decode(), atoms, exit_code=status)
    frame = DatasetFrame(
        args.case.name, "candidate", args.source_group, atoms, label,
        provenance={"structure_sha256": sha256(structure.read_bytes()).hexdigest(),
                    "log_sha256": sha256(log).hexdigest()},
    )
    write_nep_dataset(args.output, [frame])
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
