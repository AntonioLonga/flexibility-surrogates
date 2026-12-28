# Flexibility surrogates

Minimal, standalone reproduction of the paper's **RQ1–RQ4**: MLP/GNN prediction
of flexibility and loadability, input ablations, learned FirstEstimate cascades
and runtime comparisons. Includes the 2,780 original networks, fixed split,
24 trained checkpoints and identified predictions. No download is needed.

## Run

```bash
conda env create -f environment.yml
conda activate flexibility-surrogates
python -m ipykernel install --user --name flexibility-surrogates
jupyter notebook
```

Open `notebooks/`, select the **flexibility-surrogates** kernel, then **Run All**.
CPU is sufficient. Notebooks 01 and 03 also reload checkpoints and verify inference.

| Notebook | Contents |
| --- | --- |
| `01_accuracy.ipynb` | Data example, test metrics, agreement plots and daily profiles |
| `02_features_and_horizon.ipynb` | Four feature sets × two horizons × two architectures |
| `03_first_estimate_cascade.ipynb` | Auxiliary FE predictors and frozen two-stage cascades |
| `04_runtime.ipynb` | Physical/neural times and accuracy–runtime comparison |

`surrogates/` holds the shared code; `data/` and `artifacts/` hold the supplied
inputs/results. JSON networks are read directly from `data/networks.zip`.

## Retrain (optional)

From this folder; CUDA is recommended. All three seeds and the original
2,500-epoch maximum/restart protocol are used by default.

```bash
python -m surrogates.experiments all --device cuda
# Or separately: direct, upstream, grid, cascade (in that order).
python -m surrogates.experiments direct --device cpu --epochs 1 --seeds 1 --output outputs/smoke
python -m surrogates.benchmark --output outputs/timing --device cpu
python -m unittest discover -s tests -v
```

New runs go to `outputs/`; compatible completed seeds are reused. Changed code
or settings require a new output directory. One-epoch runs only test execution.
Set `RESULTS` in notebooks 01–03 to a complete new run to inspect it.
For optional physical reruns, install `pyomo==6.10.1` and CPLEX separately, then:
`python -m surrogates.physical --output outputs/physical --solver /path/to/cplex`.

## Interpretation

- Scores use active test bus-hours: 418 graphs, 581 buses, 13,944 observations.
  Variability is population SD across seeds 1–3 on one fixed graph split.
- Notebooks calculate scores from supplied predictions. Some rounded PDF values
  differ; notebook 03 displays the comparison. RQ2 keeps the archived grid separate
  from the newer daily repetitions. Provenance is in `artifacts/provenance.json`.
- Both FE profiles are replaced together; downstream models stay frozen.
  Full-day models assume all 24 input hours are available. Units remain `[unit]`.
- Runtime totals sum separately measured stages. Archived physical jobs used up
  to four concurrent processes; neural inference was sequential on the same machine.
  New timings and training results depend on hardware/software and random state.
- Storage, recurrent pilots, residual models and operational-feasibility RQ5 are
  outside this package. The dataset-generation pipeline is not included.
