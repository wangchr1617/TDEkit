# Five recoil and analysis examples

In a [TDEkit 1.1.0 source checkout](https://github.com/wangchr1617/TDEkit), run `python -m pip install . "matplotlib>=3.6"`. Stay at the repository root. Run each downloaded file with Python. The A scripts generate PNGs on the CPU. The C example checks external-engine settings with mock inputs. No script launches an engine.

| Example | Input | What to check |
| --- | --- | --- |
| A · [Launch velocity](examples/launch.py) | Ideal Si64 | Reconstruct the requested kinetic energy |
| A · [Local forces](examples/local_error.py) | Synthetic labels | Find a large local error after reordering atoms |
| A · [Damage probability](damage_scan.md) | Synthetic trials | Account for a missing trial at 25 eV |
| A · [Ge–Te repulsion](pair_force.md) | Bundled NEP file | Check force and switching radius for the ZBL term |
| C · [LAMMPS preflight](examples/inspect_si.py) | Mock SW and MACE inputs | Compare Python and CLI plans without executing them |

## A · Launch a stationary Si atom along [110]

[Download launch.py](examples/launch.py){ .md-button download }

```python
--8<-- "launch.py:compute"
```

![Ideal silicon projected along z and launch speed as a function of kinetic energy](examples/launch.png){ .plot }

In this projection darker blue indicates larger z. The arrow gives the launch direction. The ideal crystal has 64 atoms, with some sites superimposed in projection. The selected atom starts at rest. At 1 eV its x and y velocity components are both about 18.535 Å/ps. The script checks the kinetic energy in ASE units before converting the velocity for display. For a moving atom, adding the same velocity increment introduces a cross term in the kinetic energy change.

## A · Match atoms by source ID

[Download local_error.py](examples/local_error.py){ .md-button download }

```python
--8<-- "local_error.py:compute"
```

![Synthetic vector errors after matching atom IDs](examples/local_error.png){ .plot }

The component RMSE across 18 entries is 0.0503 eV/Å. Atom 14 still exceeds the illustrative site limit with a vector error of 0.20 eV/Å. For real data, establish a common geometry, coordinate frame and atom identity before comparing forces.

## C · Inspect a single recoil with two LAMMPS styles

[Download inspect_si.py](examples/inspect_si.py){ .md-button download }

The script reuses `examples/si_recoil_job.py` to create a temporary 216-atom Si job. It inspects an SW input, then replaces the potential and launch command using `standalone_mace` for ML-IAP/Kokkos. Both fixtures use inert bytes and the Python executable as a stand-in for LAMMPS. Never submit these fixtures.

```python
--8<-- "inspect_si.py:compute"
```

Each preflight plans a single 1 eV event with eight 0.125 fs steps and output every four steps. The times are planned samples. For a real [engine job](tde-job.md), supply a verified executable and potential. For MACE, also verify the export digest independently as described in the [joint tutorial](joint.md).
