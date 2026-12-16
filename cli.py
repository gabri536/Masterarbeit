"""Command line interface.

    python cli.py run configs/recovery.yaml [--out DIR] [--name TAG] [--no-plot] [--plots a,b]
                     [--formats png,pdf] [--save-iterates none|selected|all] [--trials-to-save 0,1]
                     [--every K] [--diagnostics] [--set key.sub=value ...]
    python cli.py plot RUN_DIR [--plots a,b] [--formats png,pdf] [--set output.plot_options.x.y=...]
    python cli.py compare RUN_DIR RUN_DIR ... [--key m=50] [--metric rel_error] [--out DIR]
    python cli.py list
"""
import argparse
import sys
import time
from pathlib import Path

from recovery.algorithms import ALGORITHMS
from recovery.config import load_config, set_dotted
from recovery.experiments import EXPERIMENTS, get_experiment
from recovery.projections import PROJECTIONS
from recovery.storage import RunStore

CODE_DIR = Path(__file__).resolve().parent


def _csv(s: str) -> list[str]:
    return [x for x in s.split(",") if x]


def cmd_run(args):
    overrides = list(args.set or [])
    if args.out:
        overrides.append(f"output.root={Path(args.out).resolve()}")   # --out: relative to cwd
    if args.name:
        overrides.append(f"output.name={args.name}")
    if args.formats:
        overrides.append(f"output.formats=[{args.formats}]")
    if args.save_iterates:
        overrides.append(f"recording.iterates={args.save_iterates}")
    if args.trials_to_save:
        overrides.append(f"recording.trials=[{args.trials_to_save}]")
    if args.every:
        overrides.append(f"recording.every={args.every}")
    if args.diagnostics:
        overrides.append("recording.diagnostics=true")
    if args.no_plot:
        overrides.append("output.plots=[]")
    elif args.plots:
        overrides.append(f"output.plots=[{args.plots}]")

    raw = load_config(args.config, overrides)
    exp = get_experiment(raw["experiment"])(raw)
    out = exp.cfg["output"]
    root = Path(out["root"])
    root = root if root.is_absolute() else CODE_DIR / root           # config: relative to Code/
    store = RunStore.create(root, exp.name, out["name"])
    store.save_config(exp.cfg)
    store.log(f"run directory: {store.path}")

    t0 = time.time()
    exp.run(store)
    store.log(f"total time {time.time() - t0:.0f}s")
    exp.make_plots(store)


def cmd_plot(args):
    store = RunStore(args.run_dir)
    cfg = store.load_config()
    for o in args.set or []:
        set_dotted(cfg, o)
    exp = get_experiment(cfg["experiment"])(cfg)
    which = _csv(args.plots) if args.plots else None
    exp.make_plots(store, which, _csv(args.formats) if args.formats else None)


def cmd_compare(args):
    from recovery.plotting.convergence import plot_compare

    stores = [RunStore(p) for p in args.run_dirs]
    out = RunStore.create(Path(args.out).resolve(), "compare", args.name)
    out.save_config({"experiment": "compare", "runs": [str(s.path) for s in stores], "key": args.key})
    options = {"metric": args.metric, "algos": _csv(args.algos) if args.algos else None}
    plot_compare(stores, args.key, options, _csv(args.formats), out)


def cmd_list(args):
    print("experiments:")
    for name, cls in EXPERIMENTS.items():
        print(f"  {name:14s} plots: {', '.join(cls.plots)}   (default: {', '.join(cls.default_plots)})")
    print("algorithms:")
    for name, cls in ALGORITHMS.items():
        print(f"  {name:14s} {cls.__module__}.{cls.__name__}")
    print("projections (head/tail):")
    for name, cls in PROJECTIONS.items():
        print(f"  {name:14s} {cls.__name__}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sparse low-rank recovery experiments")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run an experiment from a YAML config")
    r.add_argument("config")
    r.add_argument("--out", help="output root directory (default: results)")
    r.add_argument("--name", help="tag appended to the run directory name")
    r.add_argument("--plots", help="comma separated plots to create (default: experiment default)")
    r.add_argument("--no-plot", action="store_true", help="only save data")
    r.add_argument("--formats", help="figure formats, e.g. png,pdf")
    r.add_argument("--save-iterates", choices=["none", "selected", "all"])
    r.add_argument("--trials-to-save", help="trial indices for --save-iterates selected, e.g. 0,1")
    r.add_argument("--every", type=int, help="store every k-th iterate")
    r.add_argument("--diagnostics", action="store_true", help="record support overlaps / projection norms")
    r.add_argument("--set", action="append", metavar="KEY=VALUE", help="override any config entry")
    r.set_defaults(func=cmd_run)

    p = sub.add_parser("plot", help="(re)create plots of a finished run")
    p.add_argument("run_dir")
    p.add_argument("--plots")
    p.add_argument("--formats")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="e.g. output.plot_options.convergence.keys=[m=50]")
    p.set_defaults(func=cmd_plot)

    c = sub.add_parser("compare", help="overlay convergence curves of several runs")
    c.add_argument("run_dirs", nargs="+")
    c.add_argument("--key", help="parameter point, e.g. m=50 (default: first in each run)")
    c.add_argument("--metric", default="rel_error", choices=["rel_error", "residual"])
    c.add_argument("--algos")
    c.add_argument("--out", default=str(CODE_DIR / "results"))
    c.add_argument("--name")
    c.add_argument("--formats", default="png")
    c.set_defaults(func=cmd_compare)

    sub.add_parser("list", help="list experiments, algorithms, projections").set_defaults(func=cmd_list)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
