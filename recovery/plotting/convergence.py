"""Error curves per iteration: median over trials with a quantile band.

options (config output.plot_options.convergence or `--set`):
    keys:     parameter points to show, e.g. ["m=50", "m=100"]  (default: up to 4, evenly spread)
    algos:    algorithm names (default: all)
    metric:   rel_error | residual   (default rel_error)
    quantiles: [lo, hi]              (default [0.25, 0.75])
"""
import numpy as np

from recovery.plotting.style import PALETTE, algo_styles, apply_style, plt, save_figure


def _spread(keys: list, k: int = 4) -> list:
    if len(keys) <= k:
        return keys
    return [keys[i] for i in np.linspace(0, len(keys) - 1, k).round().astype(int)]


def hold_last(curves: np.ndarray) -> np.ndarray:
    """(trials, iters) NaN-padded -> finished trials held at their last value (forward fill)."""
    held = np.array(curves, dtype=float)
    for row in held:
        last = np.where(~np.isnan(row))[0]
        if len(last):
            row[last[-1] + 1:] = row[last[-1]]
    return held


def _band(ax, curves, color, label, quantiles):
    """Median curve over trials with a quantile band."""
    if curves.size == 0:
        return
    held = hold_last(curves)
    it = np.arange(1, held.shape[1] + 1)
    lo, hi = np.nanquantile(held, quantiles, axis=0)
    ax.plot(it, np.nanmedian(held, axis=0), color=color, lw=2, label=label)
    ax.fill_between(it, lo, hi, color=color, alpha=0.2, lw=0)


def plot_convergence(store, options: dict, formats):
    cfg = store.load_config()
    styles = algo_styles(cfg)
    algos = options.get("algos") or [a for a in styles if a in store.algorithms_with_curves()]
    metric = options.get("metric", "rel_error")
    quantiles = options.get("quantiles", [0.25, 0.75])

    curves = {a: store.load_curves(a) for a in algos}
    all_keys = list(next(iter(curves.values()), {}))
    keys = options.get("keys") or _spread(all_keys)
    if not keys:
        print("convergence: no curves stored")
        return []

    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6), sharey=True, squeeze=False)
    for ax, key in zip(axes[0], keys):
        for a in algos:
            if key in curves[a]:
                _band(ax, curves[a][key][metric], styles[a][1], styles[a][0], quantiles)
        ax.set_yscale("log")
        ax.set_xlabel("iteration k")
        ax.set_title(key)
        apply_style(ax)
    axes[0][0].set_ylabel(r"$\|X_k - Z\|_F / \|Z\|_F$" if metric == "rel_error" else r"$\|y - A(X_k)\| / \|y\|$")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Convergence (median, {int(quantiles[0]*100)}-{int(quantiles[1]*100)}% band)")
    fig.tight_layout()
    return save_figure(fig, store, f"convergence_{metric}", formats)


def plot_compare(stores: list, key: str | None, options: dict, formats, out_store):
    """Overlay curves of the same parameter point from several runs."""
    metric = options.get("metric", "rel_error")
    quantiles = options.get("quantiles", [0.25, 0.75])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    i = 0
    for store in stores:
        styles = algo_styles(store.load_config())
        for a in options.get("algos") or store.algorithms_with_curves():
            c = store.load_curves(a)
            k = key or next(iter(c), None)
            if k not in c:
                continue
            _band(ax, c[k][metric], PALETTE[i % len(PALETTE)],
                  f"{store.path.name}: {styles.get(a, (a,))[0]} [{k}]", quantiles)
            i += 1
    ax.set_yscale("log")
    ax.set_xlabel("iteration k")
    ax.set_ylabel(metric)
    apply_style(ax)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return save_figure(fig, out_store, f"compare_{metric}", formats)
