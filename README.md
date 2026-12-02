# Graph Neural ODE Digital Twins for Thermal-Hydraulic Forecasting

Code and trained model for the paper

> A. Almukhametov, D. Lim, R. Hu, and Y. Liu, "Graph Neural ODE Digital Twins
> for Control-Oriented Reactor Thermal-Hydraulic Forecasting Under Partial
> Observability," *IEEE Transactions on Nuclear Science*, vol. 73, no. 10,
> pp. 3837–3855, 2026. https://doi.org/10.1109/TNS.2026.3732134

The graph neural ODE (GNN-ODE) forecasts the temperatures of single-phase
thermal-fluid loops under given inputs (power, inlet temperatures, loop flows),
including at nodes that have no sensor. A system is described as a graph of
control volumes (which volume flows into which, where heat is exchanged, where
power and inlet temperatures enter) plus a map from data columns to the graph.
The package `thermal_gnn_ode` builds the model from that description, trains it
on time series, estimates the unsensed nodes and runs free forecasts.

The paper's test case, the SAM model of a three-loop thermal-fluid test
facility, is included with its trained weights and 35 test runs. They reproduce
the forecast errors reported in the paper (see [The SAM test case](#the-sam-test-case)).

## Model in one paragraph

Each state (temperatures, their rate of change, actuator values, loop flows)
becomes a heterogeneous graph. A message-passing encoder maps it to a latent
state $`\mathbf{z}_i`$ per node. Its messages are physics-guided: advection
scales with loop flow over volume, and heat exchange across the heat exchangers
and the heater film uses a learned, flow-dependent conductance, the harmonic
mean of the source- and destination-side flow scales:

```math
\mathrm{UA}_{\mathrm{eff}} \propto \frac{2\,S_{src}\,S_{dst}}{S_{src} + S_{dst}},
\qquad S = (\phi + \epsilon)^{\alpha_r},
```

with $`\phi`$ the loop flow normalised by its maximum and a trainable exponent
$`\alpha_r`$ per coupling group. The latent state evolves as

```math
\frac{d\mathbf{z}_i}{dt} = \alpha\left(\mathbf{f}_\theta(\tilde{\mathbf{z}}_i)
+ \boldsymbol{\gamma}_i(\tilde{\mathbf{z}}_i) \odot \mathbf{c}_\theta(\mathbf{u})\right),
```

where $`\tilde{\mathbf{z}}_i`$ is the layer-normalised latent state,
$`\mathbf{u}`$ the actuator values and loop flows, $`\boldsymbol{\gamma}_i`$ a
sigmoid gate and $`\alpha`$ a learned scale. It is integrated with RK4 over the
time step, and a head maps the result to each node's temperature change.
Unsensed ("hidden") nodes are initialised by a linear estimator (TGMI) from
their measured neighbours and the operating point.

## Install

```
pip install -r requirements.txt
```

## Describing a system

A system is a directory with three files (see `configs/sam_tff/`):

| file | contents |
|---|---|
| `topology.yaml` | nodes, edges, loops, couplings, materials |
| `signals.yaml` | the data column for every plant node, actuator and loop |
| `model.yaml` | feature scaling, control order, hidden nodes, estimator inputs, architecture |

**Nodes** have `ntype` `plant` (a control volume with a temperature state; give
its `volume`, `loop`, optionally a solid `material`), `actuator`
(`variable: power` in W or `temperature` in K) or `ambient` (exactly one).

**Edges** have `rtype`:

| relation | between | meaning |
|---|---|---|
| `advects_to` | plant→plant, actuator→plant | transport by the flow of `loop` |
| `conducts_to` | plant→plant | heat exchange; `coupling: <name>` makes it flow-dependent |
| `boundary` | actuator→plant, ambient→plant | power input, heat loss |

**Couplings** name the flow-dependent exchangers (heat exchangers, heater
film). Each coupling has its own trainable strength; couplings in the same
`group` share a trainable flow exponent and flow scale. Any number of loops,
couplings and groups is allowed.

**Hidden nodes** (`model.yaml`) are plant nodes without a sensor in operation
(observability mask $`m_i = 0`$). Each lists the measured neighbours (plant nodes
or actuators) its estimator uses. Training still needs their values in the
data (e.g. from simulation).

The order of nodes and edges, the control order, the loops and the couplings
define a trained model: checkpoints record them, and loading a checkpoint with
a config that differs is an error.

## Data

One CSV per run, with a time column and the columns named in `signals.yaml`
(temperatures in K, power in W, mass flows in kg/s). A split file lists one CSV
path per line, relative to a data root. Files may be gzip-compressed
(`.csv.gz`).

`scripts/export_dataset.py --config <system> --data-root <raw data> --out <dir> --verify`
writes a shareable copy that keeps only the columns named in `signals.yaml`,
copied as text without rounding. It also writes split files and SHA-256
checksums, then checks that every run reads back to identical values.

## Workflow

```
# 1. estimator for hidden nodes (least squares on the training split)
python scripts/fit_estimator.py --config configs/my_system --data-root DATA --out weights/my_system/estimator.json

# 2. training (settings: configs/train_example.yaml; GPUs: --gpus 0 1; CPU: --gpus)
python scripts/train.py --config configs/my_system --train configs/train_example.yaml \
    --data-root DATA --save-dir runs/my_system

# 3. forecast-error evaluation on the test split
python scripts/evaluate.py --config configs/my_system --weights weights/my_system --data-root DATA --out results/
```

Training unrolls the model over windows of consecutive steps (backpropagation
through time) as in the paper's unified training procedure: each window starts
from the recorded states at $`t`$ and $`t-1`$ with the hidden nodes from the
estimator; each later input is the model's own prediction or, with the
teacher-forcing probability, the recorded state, with the hidden nodes
re-estimated; the loss is the per-node-scaled MSE of $`dT/dt`$ over all plant
nodes. The window length and the
teacher-forcing probability follow schedules over the epochs
(`configs/train_example.yaml`: a one-step warm-up, then windows up to 64 steps).

From Python:

```python
from thermal_gnn_ode import System, GraphBuilder, MissingNodeEstimator, load_checkpoint
from thermal_gnn_ode import read_trajectory, issue_forecasts, forecast_from_snapshot

system = System.load("configs/sam_tff")
model, _ = load_checkpoint("weights/sam_tff/model.pt", system)
est = MissingNodeEstimator.load("weights/sam_tff/estimator.json", system)
builder = GraphBuilder(system)
traj = read_trajectory("run_00289/results.csv", system)
forecasts, truth, origins = issue_forecasts(model.eval(), builder, traj, est)
```

## The SAM test case

`configs/sam_tff/`: 17 plant nodes in three loops (heater loop, secondary loop,
open coolant loop), two heat exchangers and the heater film as couplings,
heater power and coolant inlet temperature as actuators, five hidden nodes
(chamber and the four heat-exchanger mid-nodes). The test split
(`configs/sam_tff/splits/test.txt`) lists the 35 test runs.

Forecast error on the 35 test runs (207 forecasts, issued every 50 s, inputs
known, hidden nodes from the estimator at the start only), from
`scripts/evaluate.py` on CPU in about 5 minutes:

| horizon | 60 s | 120 s | 180 s | 240 s | 290 s |
|---|---|---|---|---|---|
| MAE, observed nodes (K) | 1.338 | 2.221 | 2.502 | 2.662 | 3.314 |
| MAE, hidden nodes (K) | 0.920 | 1.419 | 1.675 | 1.753 | 1.973 |

```
python scripts/evaluate.py --config configs/sam_tff --weights weights/sam_tff \
    --data-root data/sam_tff_test --threads 8
```

On CPU the result is bit-identical for a fixed number of threads (checked with
8 threads, PyTorch 2.5.1). With another thread count the MAE values differ by
up to about 0.0005 K, because floating-point sums are taken in a different
order, so a value at a rounding boundary can change in the last printed digit.

The weights (`model.pt`, 6.2 MB) and the estimator (`estimator.json`) are in
`weights/sam_tff/`. The 35 SAM test runs are in `data/sam_tff_test/` (2.8 MB,
only the columns the model uses; see its README). The training and validation
runs are not included.

## Tests

```
python tests/test_general.py                 # synthetic two-loop system, no data needed
python tests/test_sam_regression.py          # needs weights/sam_tff/
```

`test_general.py` covers configuration, graphs, checkpoints, the estimator,
forecasting, the training rollout step by step, and `scripts/train.py` (window
schedule, resuming). `test_sam_regression.py` compares the SAM weights
against outputs of the original research code (`tests/reference/`): graph
tensors, estimator outputs, single and batched steps and forecasts are
reproduced exactly.

## Notes and limitations

- **LayerNorm statistics.** `norm: per_graph` (default) normalises each graph
  separately, so batched and one-at-a-time results agree. `norm: batch` pools
  the statistics over the whole batch, so a graph's prediction depends on the
  other graphs in it. For one graph at a time the two are identical.
- Plant input features are fixed: temperature, the observability mask $`m_i`$ and $`dT/dt`$.
- One ambient node; relation types are those in the table above.
- Legacy checkpoints from the original code: `scripts/convert_legacy.py`.

## Citation

If you use this code or the SAM test data, please cite the paper:

```bibtex
@article{almukhametov2026gnnode,
  author  = {Almukhametov, Akzhol and Lim, Doyeong and Hu, Rui and Liu, Yang},
  title   = {Graph Neural {ODE} Digital Twins for Control-Oriented Reactor
             Thermal-Hydraulic Forecasting Under Partial Observability},
  journal = {IEEE Transactions on Nuclear Science},
  year    = {2026},
  volume  = {73},
  number  = {10},
  pages   = {3837--3855},
  doi     = {10.1109/TNS.2026.3732134}
}
```

## Acknowledgements

This work is supported by the U.S. Department of Energy Office of Nuclear
Energy Distinguished Early Career Program under contract number DE-NE0009468.

The article this code accompanies has been co-created by UChicago Argonne, LLC,
Operator of Argonne National Laboratory ("Argonne"). Argonne, a U.S. Department
of Energy, Office of Science Laboratory, is operated under Contract No.
DE-AC02-06CH11357.

## License

Code: MIT (see `LICENSE`). SAM test data in `data/sam_tff_test/`: CC-BY-4.0.
