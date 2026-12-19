# Bracket a damage probability crossing

At which sampled energies does the fraction of damaged trials cross 50%? Use synthetic endpoints for one direction, including one missing measurement.

[Download Python script](examples/damage_scan.py){ .md-button download }

## Set up

Install `python -m pip install tdekit "matplotlib>=3.6"`. This example constructs counts directly and needs neither OVITO nor an MD engine.

```python
--8<-- "damage_scan.py:imports"
```

## Count valid trials at 500 fs

Define damage as at least one vacancy. Each energy has twelve planned trials. One endpoint at 25 eV is missing. Passing `None` keeps that trial out of the denominator.

```python
--8<-- "damage_scan.py:compute"
```

## Plot pointwise Wilson intervals

```python
--8<-- "damage_scan.py:plot"
```

![Damage probabilities with Wilson intervals and a highlighted 25 to 30 eV bracket](examples/damage_scan.png){ .plot }

## Read the result

At 25 eV, **5/11** valid trials show damage. At 30 eV the fraction is **7/12**. The shaded band marks adjacent sampled energies bracketing 0.5. Each error bar describes a probability at one energy. The band is neither a confidence interval nor a measured material threshold.

Set the threshold to 0.6 and rerun. For a real scan, use [lattice occupancy](occupancy.md) at the same observation time and independent starting states. Report missing repeats and all upward crossings.
