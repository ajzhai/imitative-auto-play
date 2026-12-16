"""Figure 5: per-minute object motion over the course of 5-minute auto-play rollouts.

    python -m analysis.plot_motion_over_time   # reads work_dirs/motion/<env>_auto_bins.json
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'Nimbus Roman', 'Times', 'STIXGeneral'],
    'mathtext.fontset': 'stix',
    'font.size': 18,
    'axes.labelsize': 18,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 17,
    'pdf.fonttype': 42,
})

ENVS = ("mug", "bottle", "sweep")


def load_group(env: str, motion_dir: Path, n_bins: int = 5) -> list:
    """[per-minute object translation, per-minute object rotation] bin means for one environment,
    from ``analysis.analyze_object_motion <env>_auto.yaml --bin-seconds 60 --out ...``."""
    bins = json.load(open(motion_dir / f"{env}_auto_bins.json"))["overall"]["bins"][:n_bins]
    return [[b["obj_trans"][0] for b in bins], [b["obj_rot"][0] for b in bins]]


# Per-60s bin means, plotted at bin midpoints.
bin_minutes = [0.5, 1.5, 2.5, 3.5, 4.5]

y_labels = ['Per-Minute Obj. Translation (m)', 'Per-Minute Obj. Rotation (rad)']
colors = {'mug': '#2a78d6', 'bottle': '#eb6834', 'sweep': '#1baf7a'}

def main() -> None:
    ap = argparse.ArgumentParser(description="Figure 5: object motion rate over auto-play rollout time.")
    ap.add_argument("--motion-dir", type=Path, default=Path("work_dirs/motion"))
    ap.add_argument("--out", default="work_dirs/figures/fig5_motion_over_time")
    args = ap.parse_args()
    out = args.out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    groups = {env: load_group(env, args.motion_dir) for env in ENVS}

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for i, ax in enumerate(axes):
        for name, data in groups.items():
            ax.plot(bin_minutes, data[i], color=colors[name], linewidth=2, marker='o', markersize=8,
                    markeredgecolor='white', markeredgewidth=1, zorder=3)
        ax.set_xlabel('Rollout Time (minutes)')
        ax.set_ylabel(y_labels[i])
        ax.set_xlim(0, 5)
        ax.set_ylim(bottom=0)
        ax.grid(True, color='#e5e5e5', linewidth=0.8, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    handles = [Line2D([], [], color=color, linewidth=2, marker='o', markersize=8,
                      markeredgecolor='white', label=name.capitalize())
               for name, color in colors.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0),
               ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.5)
    fig.savefig(f'{out}.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{out}.pdf', bbox_inches='tight')
    print(f"wrote {out}.png / .pdf")


if __name__ == "__main__":
    main()
