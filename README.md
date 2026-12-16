# Sparse low-rank recovery experiments

```
python cli.py list                                   # experiments, algorithms, projections, plots
python cli.py run configs/recovery.yaml              # success rate vs m
python cli.py run configs/single_run.yaml            # one parameter point, full iterates
```

Useful options for `run`:

| option | effect |
|---|---|
| `--out DIR` / `--name TAG` | output root / tag of the run directory |
| `--plots a,b` / `--no-plot` / `--formats png,pdf` | which figures to make |
| `--save-iterates none\|selected\|all`, `--trials-to-save 0,1`, `--every K` | full iterates |
| `--diagnostics` | support overlaps and projection norms per iteration |
| `--set key.sub=value` | override any config entry, e.g. `--set trials=5 --set problem.n=80` |

Re-plot or compare finished runs (from the saved data only):

```
python cli.py plot results/recovery/<run> --plots convergence,iterates --formats pdf \
       --set "output.plot_options.convergence.keys=[m=40,m=60]"
python cli.py compare results/recovery/<runA> results/recovery/<runB> --key m=50
```

Relative `output.root` in a config resolves against `Code/`, `--out` against the current directory.

## Run directory

```
results/<experiment>/<timestamp>[_<name>]/
  config.yaml   log.txt   summary.npz
  curves/<algo>/<key>.npz             final_errors, rel_error, residual (trials x iters, NaN padded), diag_*
  iterates/<algo>/<key>_trial<t>.npz  iteration, X, grad, head, *_support, Z, true_support
  figures/
```
Load the data in a notebook with `recovery.storage.RunStore(path)` (`load_summary`, `load_curves`, `list_iterates`, `load_iterates`).

## Layout

```
recovery/
  utils/linalg.py, utils/metrics.py   static helpers
  problem.py        ProblemGenerator, Problem, GaussianMeasurement
  projections.py    IdentityHead, Alg1Head, Alg2Head, BisparseTail
  algorithms/       Algorithm base + registry, iht.py, wirtinger_flow.py
  initialization.py SpectralInit (Wirtinger flow)
  losses.py         SquareLoss (Wirtinger flow)
  step_sizes.py     ConstantStep, PaperSchedule (Wirtinger flow)
  recording.py      RecordingConfig, Recorder
  simulation.py     runs all algorithms on the same instances
  experiments/      recovery, single_run
  storage.py        RunStore
  plotting/         style (colors/labels), recovery, convergence
```

## Adding an algorithm

```python
# recovery/algorithms/my_algo.py
from recovery.algorithms.base import Algorithm, SolveResult, register

@register("my_algo")
class MyAlgo(Algorithm):
    def __init__(self, max_iter=300, step=1.0):
        ...
    def solve(self, problem, recorder=None):
        X = ...
        for k in range(self.max_iter):
            ...
            if recorder is not None:
                recorder.step(k, X, rel_error=..., residual=..., grad=...)   # any named parts
        return SolveResult(X=X, n_iter=k + 1)
```
Import it in `recovery/algorithms/__init__.py`, then use it in a config:
`algorithms: {mine: {type: my_algo, step: 0.5, label: "My algorithm"}}`.
A new projection: subclass `Projection`, implement `support(M, s)`, add it to `PROJECTIONS`.

