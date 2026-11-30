# SAM test runs

The 35 held-out SAM transients used for the forecast-error results (Section IV-C)
of:

> A. Almukhametov, D. Lim, R. Hu, Y. Liu, "Graph Neural ODE Digital Twins for
> Control-Oriented Reactor Thermal-Hydraulic Forecasting Under Partial
> Observability," IEEE Transactions on Nuclear Science, vol. 73, no. 10,
> pp. 3837–3855, 2026. https://doi.org/10.1109/TNS.2026.3732134

Simulated with the System Analysis Module (SAM) model of the three-loop
thermal-fluid test facility. Each file keeps only the 23 columns the model
reads. The values are copied as text from the SAM output, with no rounding and
no dropped rows.

## Layout

```
splits/test.txt                 the 35 runs
<sweep>/<run>/results.csv.gz    one run: time series, 23 columns
<sweep>/<run>/params.json       the settings of that run
MANIFEST.json                   columns, signal map, rows and SHA-256 of every file
SHA256SUMS                      checksums (sha256sum -c SHA256SUMS)
```

Time starts at -200 s, the SAM initialisation; the model uses t >= 0.

## Columns

| column | graph node (`configs/sam_tff`) | quantity | unit |
|---|---|---|---|
| `time` | | time | s |
| `TH_avg` | T_heater | heater rods, average temperature | K |
| `Branch_Chamber:temperature` | Ch (hidden) | mixing chamber | K |
| `TF12`, `TF13`, `TF14` | L1h1, L1h2, L1h3 | loop 1 hot leg | K |
| `T_HX1_pri_mid` | HX1_L1 (hidden) | HX1 primary side, mid node | K |
| `TF15`, `TF11` | L1c1, L1c2 | loop 1 cold leg | K |
| `T_HX1_sec_mid` | HX1_L2 (hidden) | HX1 secondary side, mid node | K |
| `TF22`, `TF23`, `TF24` | L2h1, L2h2, L2h3 | loop 2 hot leg | K |
| `T_HX2_pri_mid` | HX2_L2 (hidden) | HX2 primary side, mid node | K |
| `TF25`, `TF21` | L2c1, L2c2 | loop 2 cold leg | K |
| `T_HX2_sec_mid` | HX2_L3 (hidden) | HX2 secondary side, mid node | K |
| `TF32` | L3out | loop 3 outlet | K |
| `TF31` | T3_in (input) | loop 3 inlet temperature | K |
| `reactor:power` | PWR (input) | heater power | W |
| `FM1`, `FM2`, `FM3` | loops L1, L2, L3 | mass flow rate | kg/s |

"Hidden" nodes have no sensor on the physical facility. Their simulated values
are used for scoring only. In forecasting the model starts them from the
topology-guided estimator.

## Reproducing the forecast errors

From the repository root:

```
python scripts/evaluate.py --config configs/sam_tff --weights weights/sam_tff \
    --data-root data/sam_tff_test --threads 8
```

This gives hidden-node MAE 0.920 / 1.675 / 1.973 K and observed-node MAE
1.338 / 2.502 / 3.314 K at 60 / 180 / 290 s, over 207 forecasts.

## License

CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). Please cite the
article above when using these data.
