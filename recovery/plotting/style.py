"""Single source of plot styling: colors, labels, axes style, saving."""
import matplotlib

matplotlib.use("Agg")   # files only; no window needed
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#9b59b6", "#e3b505", "#d6336c", "#5c6770", "#17a2b8"]


def algo_styles(cfg: dict) -> dict[str, tuple[str, str]]:
    """{algo_name: (label, color)} from the config's `algorithms` section (label/color keys optional)."""
    from recovery.algorithms import build_algorithm

    out = {}
    for i, (name, spec) in enumerate(cfg.get("algorithms", {}).items()):
        label = spec.get("label")
        if label is None:
            try:
                label = build_algorithm(spec).default_label()
            except Exception:
                label = name
        out[name] = (label, spec.get("color", PALETTE[i % len(PALETTE)]))
    return out


def apply_style(ax):
    ax.grid(alpha=0.3, lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save_figure(fig, store, name: str, formats=("png",), **kwargs) -> list:
    paths = []
    for fmt in formats:
        path = store.figure_path(name, fmt)
        fig.savefig(path, dpi=150, **kwargs)
        paths.append(path)
        print(f"plot saved to {path}")
    plt.close(fig)
    return paths
