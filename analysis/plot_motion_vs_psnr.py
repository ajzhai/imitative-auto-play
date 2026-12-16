"""Figure 4: object and robot motion in each world-model training set vs. prediction PSNR.

    python -m analysis.plot_motion_vs_psnr   # reads work_dirs/motion/ and work_dirs/eval/task_rollouts/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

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
# Order of the four world-model training sets per environment: points 1 and 4 are human-only (H),
# points 2 and 3 add auto-play (H+A).
LABELS = ("h2", "h2_a2", "h2_a4", "h4")


def load_group(env: str, motion_dir: Path, eval_dir: Path) -> list:
    """[obj translation, obj rotation, arm proprio motion, hours, PSNR] lists for one environment.

    Motion totals come from ``analysis.analyze_object_motion --out`` run on each training mixture
    (train split); PSNR is the task-policy-rollout prediction quality (Table 2) from
    ``world_model.evaluate``.
    """
    x1, x2, x3, x4, y = [], [], [], [], []
    for lab in LABELS:
        m = json.load(open(motion_dir / f"{env}_{lab}.json"))["overall"]
        x1.append(m["obj_trans"])
        x2.append(m["obj_rot"])
        x3.append(m["prop_arm"])
        x4.append(m["hours"])
        r = json.load(open(eval_dir / f"{env}_{lab}" / "results.json"))
        y.append(r["overall"]["vs_gt"]["psnr"])
    return [x1, x2, x3, x4, y]


x_labels = ['Object Translation (m)', 'Object Rotation (rad)', 'Proprio Motion (rad)', 'Hours']
y_labels = ['PSNR']
groups = {}  # filled in main(): env -> [x1, x2, x3, x4, y]
colors = {'mug': '#2a78d6', 'bottle': '#eb6834', 'sweep': '#1baf7a'}
# Points 1 and 4 in each list are (H); points 2 and 3 are (H+A).
categories = {'(H)': ([0, 3], 'o'), '(H+A)': ([1, 2], 's')}



def minmax(y):
    y = np.asarray(y)
    return (y - y.min()) / (y.max() - y.min())


def mean_norm(y):
    y = np.asarray(y)
    return y / y.mean()


def plot(norm, ylabel, out_stem, fit=False):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.75), sharey=True)
    for i, ax in enumerate(axes):
        all_x, all_y = [], []
        for name, data in groups.items():
            x = np.asarray(data[i])
            y = norm(data[4]) if norm else np.asarray(data[4])
            all_x.append(x)
            all_y.append(y)
            for idx, marker in categories.values():
                ax.scatter(x[idx], y[idx], s=70, color=colors[name], marker=marker,
                           edgecolors='white', linewidths=1, zorder=3)
        if fit:
            # One least-squares line and Pearson r over all points pooled across groups.
            all_x, all_y = np.concatenate(all_x), np.concatenate(all_y)
            res = stats.linregress(all_x, all_y)
            xs = np.array([all_x.min(), all_x.max()])
            ax.plot(xs, res.intercept + res.slope * xs, color='#555555', linewidth=1.5,
                    linestyle='--', zorder=2)
            ax.text(0.97, 0.05, f'$r$ = {res.rvalue:.2f}',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=15)
        ax.set_xlabel(x_labels[i])
        ax.grid(True, color='#e5e5e5', linewidth=0.8, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    handles = [Line2D([], [], linestyle='', marker=m, markersize=11, color=color,
                      markeredgecolor='white', label=f'{name.capitalize()} {cat}')
               for name, color in colors.items() for cat, (_, m) in categories.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0),
               ncol=6, frameon=False, handletextpad=0.2, columnspacing=1.2)
    fig.savefig(f'{out_stem}.png', dpi=200, bbox_inches='tight')
    fig.savefig(f'{out_stem}.pdf', bbox_inches='tight')


def main() -> None:
    ap = argparse.ArgumentParser(description="Figure 4: training-data motion vs prediction PSNR.")
    ap.add_argument("--motion-dir", type=Path, default=Path("work_dirs/motion"))
    ap.add_argument("--eval-dir", type=Path, default=Path("work_dirs/eval/task_rollouts"))
    ap.add_argument("--out", default="work_dirs/figures/fig4_motion_vs_psnr")
    args = ap.parse_args()
    for env in ENVS:
        groups[env] = load_group(env, args.motion_dir, args.eval_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plot(mean_norm, 'Normalized PSNR', args.out, fit=True)
    print(f"wrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
