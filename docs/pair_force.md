# Check the Ge–Te repulsive force

Read the flexible ZBL term from the supplied NEP file and compare its analytical radial force with a numerical derivative through the switching region.

[Download Python script](examples/pair_force.py){ .md-button download }

## Set up

From the [TDEkit source checkout](https://github.com/wangchr1617/TDEkit), run `python -m pip install . "matplotlib>=3.6"`. Stay at the repository root for the bundled potential.

```python
--8<-- "pair_force.py:imports"
```

## Differentiate the switched energy

Read the actual element order from the file. Check the derivative strictly inside the switching region and test the outer cutoff separately. Positive radial force denotes repulsion.

```python
--8<-- "pair_force.py:compute"
```

## Locate the switch

```python
--8<-- "pair_force.py:plot"
```

![Ge–Te ZBL energy and radial force with the switching region shaded](examples/pair_force.png){ .plot }

## Read the result

The model stores Te before Ge. The shaded region runs from **1.0 to 2.0 Å**. The ZBL term vanishes at the outer radius. The full model still includes the learned NEP contribution.

Compare like-element pairs by changing the pair selection. Before fitting, check energy zeros and signs in the [NEP–ZBL guide](nep-zbl.md).
