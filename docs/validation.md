# Engine validation

For recorded Si runs using LAMMPS SW and MACE ML-IAP, see the [joint tutorial and validation report](joint.md).

## 2026-11-11

| Engine | Executed test | What was verified |
| --- | --- | --- |
| LAMMPS 30 Sep 2026, macOS | 32 Ar atoms, 4 NVE steps, 0 and 1 eV | Two frames per case, sorted atom IDs, finite positions and velocities, and initial PKA energy recovered from the dump |
| CP2K 2026.2 (`67b5da8`), macOS | Quickstep PBE water molecule, two 0.1 fs NVE steps, 0 and 1 eV | Three converged SCF calculations and three position/velocity frames per case, finite energies, correct initial velocities and kinetic energy |
| GPUMD 5.3, GPU | 96 GeTe atoms, 0 and 1 eV | Clean completion marker, reference and final frames, finite thermo/restart outputs, expected initial recoil velocity, external OVITO container execution, and zero Frenkel pairs per case |

The GPUMD executable SHA-256 was `15605ebbd78a2910269a992b0e1d7779634a5179fa8009e37c565346294592e6`. All 25 returned outputs/receipts and 13 staged inputs matched their SHA-256 manifests.

Running native OVITO 3.17.1 on macOS through TDEkit's default interpreter produced byte-identical defect summaries from both downloaded trajectories. A separate two-frame fixture with one known vacancy and interstitial returned exactly one Frenkel pair.

The flexible-ZBL example was tested against a synthetic Te–Ge reference (30 training distances, 4 disjoint holdout distances). Holdout RMSE was `4.58e-13 eV` in energy and `2.89e-14 eV/Å` in force, confirming the fitting and export workflow on a known analytical curve.

These tests confirm software behavior for the specified inputs; they do not establish TDE convergence or interatomic-potential transferability.

## GPUMD check of the exported ZBL parameters

Six fixed-geometry single points were run on GPU with the same GPUMD binary, comparing the difference between the original and candidate full potentials against the analytical ZBL difference (keeping the NEP backbone fixed):

| Te–Ge distance (Å) | GPUMD energy difference (eV) | GPUMD outward force difference (eV/Å) |
| ---: | ---: | ---: |
| 0.8 | 199.19708252 | 694.40869141 |
| 1.5 | 10.26911068 | 63.92317200 |
| 2.2 | 0 | 0 |

Maximum absolute differences relative to the Python evaluator were `2.39e-5 eV` and `4.54e-4 eV/Å`, well below the `0.003 eV` and `0.003 eV/Å` test limits.

## Bounded TDE search on GPUMD

On GPU with the same GPUMD binary and OVITO container, we reran the 0 and 1 eV smoke cases and exercised `find_tde` up to its exact `0.75 eV` limit. Two explicit initial states were tested at 0.5 and 0.75 eV; all four runs yielded zero Frenkel pairs, so the search correctly reported no crossing in that window. (This run used generated initial velocities and a 0.2 fs window; positive crossings and verification failures are covered by regression tests with controlled defect probabilities.)

All four case receipts, initial-state hashes, staged input hashes, completion markers, two-frame trajectories, and finite thermo logs passed independent checks after transfer.

## Unified single-recoil API

On 2026-11-11, the same `run_recoil` entry point passed both 0 eV and 1 eV impulse checks using existing example inputs:

| Engine and platform | Verified trajectory |
| --- | --- |
| LAMMPS 30 Sep 2026, macOS | 32 Ar atoms, 0 and 0.4 fs, explicit atom IDs, initial velocity, and PKA kinetic energy (plus a rotated 27-atom triclinic case confirming basis restoration). |
| CP2K 2026.2, macOS | Quickstep PBE water, 0, 0.1, and 0.2 fs, three converged SCF steps per case, with frames and energy tables reproducing 0 and 1 eV initial kinetic energies. |
| GPUMD 5.3, GPU | 96 GeTe atoms, 0 and 0.2 fs, recovering 0 and 0.99999990 eV initial PKA kinetic energy from dumped velocities. |

All 23 output/receipt files and 18 staged inputs matched their SHA-256 manifests, and transferred trajectories passed a second read with the current library.
