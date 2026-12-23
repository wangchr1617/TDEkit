# Flexible NEP–ZBL fitting and comparison

Install the optional SciPy dependency with `pip install "tdekit[fit]"` (or `python -m pip install ".[fit]"` from a checkout). `read_flexible_zbl` reads legacy flexible ZBL files with a `nep3_zbl`, `nep4_zbl`, or `nep5_zbl` header and `zbl 0 0`, verifies the scalar count, and returns pair parameters in the model's own species order. Evaluating a pair gives the cosine-switched ZBL energy contribution (eV) and outward radial force (eV/Å):

```python
from tdekit.zbl import read_flexible_zbl

first = read_flexible_zbl("nep_a.txt")
second = read_flexible_zbl("nep_b.txt")
a = next(key for key in first if sorted(key) == ["Ge", "Te"])
b = next(key for key in second if sorted(key) == ["Ge", "Te"])
distances = [0.5, 0.8, 1.0, 1.5, 2.0]
energy_a, force_a = first[a].evaluate(a, distances)
energy_b, force_b = second[b].evaluate(b, distances)
```

Prepare a CSV with header `split,distance_angstrom,target_energy_ev,target_force_ev_per_angstrom`, splitting distances strictly into disjoint `train` and `holdout` rows. Because the target is the **ZBL contribution alone**, subtract the fixed NEP backbone's energy and radial force from your reference values using a consistent energy zero and force sign (absolute dimer energies need an explicit baseline first):

```bash
python examples/fit_nep_zbl.py nep.txt pair.csv fit-ge-te \
  --pair Ge Te --energy-scale 10 --force-scale 100
```

Fitting keeps both cutoffs and all four decay rates fixed while estimating four nonnegative amplitudes by least squares, dividing energy and force residuals by `--energy-scale` and `--force-scale`. The exported candidate keeps the original NEP backbone and every unfitted pair unchanged, writing SHA-256 hashes, fitted parameters, and train/holdout RMSE (with holdout scored after fitting).

Regression tests verify analytical forces, switching boundaries, synthetic parameter recovery, retention of original negative amplitudes on load, and non-destructive export. Because an isolated ZBL term is not the full NEP+ZBL prediction, validate the exported potential inside your target MD engine against independent total energies and forces before using it for irradiation studies. See the [GPUMD flexible ZBL parameter definition](https://gpumd.org/nep/input_parameters/zbl.html), or [check the radial force numerically](pair_force.md) with the bundled potential.
