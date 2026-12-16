"""Success rate vs number of measurements."""
from recovery.plotting.style import algo_styles, apply_style, plt, save_figure


def plot_recovery(store, options: dict, formats):
    cfg = store.load_config()
    summary = store.load_summary()
    p = cfg["problem"]
    styles = algo_styles(cfg)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, (label, color) in styles.items():
        ax.plot(summary["m_values"], summary[f"rate_{name}"], color=color, lw=2,
                marker="o", ms=5, label=label)
    ax.set_xlabel("number of measurements m")
    ax.set_ylabel("empirical success rate")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"Recovery via (28):  n={p['n']}, s={p['s']}, r={p['r']}")
    apply_style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    return save_figure(fig, store, "recovery", formats)
