"""推定点と中央線を重ねた例の画像を作る（目視確認用）。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dataset import build  # noqa: E402
from explore_features import features  # noqa: E402
import edge_features as ef  # noqa: E402
FRAC = 0.3


def pick(samples, foot, human_dx, est_lo, est_hi, n):
    out = []
    for s in samples:
        if s.foot != foot or s.dx_cm != human_dx:
            continue
        f = features(s.block)
        if not f:
            continue
        est = 7.5 - (f["heel"] + f["fore"]) / 2
        if est_lo <= est < est_hi:
            out.append((s, f, est))
        if len(out) == n:
            break
    return out


def main(out_path: str) -> None:
    samples, _ = build()
    groups = [
        ("左足 人:調整なし / 推定:+0.5", pick(samples, "left", 0.0, 0.4, 0.75, 3)),
        ("左足 人:+1cm / 推定:+1.0", pick(samples, "left", 1.0, 0.9, 1.3, 2)),
        ("右足 人:調整なし / 推定:+0.5", pick(samples, "right", 0.0, 0.4, 0.75, 2)),
        ("右足 人:+1cm / 推定:0", pick(samples, "right", 1.0, -0.2, 0.2, 2)),
    ]
    items = [(title, *it) for title, its in groups for it in its]
    fig, axes = plt.subplots(1, len(items), figsize=(2.3 * len(items), 6.2))
    for ax, (title, s, f, est) in zip(axes, items):
        ax.imshow(-s.block, cmap="jet", vmin=0, vmax=20, aspect="equal")
        ax.axvline(7.5, color="yellow", ls="--", lw=1.5)
        hr = f["back"] - 0.1 * f["length"]
        mr = f["back"] - 0.7 * f["length"]
        ax.plot([f["heel"], f["fore"]], [hr, mr], color="white", lw=2)
        ax.plot([f["heel"]], [hr], "wo", ms=6)
        ax.plot([f["fore"]], [mr], "w^", ms=7)
        g = ef.features(s.block, FRAC)
        if g:
            ax.plot([g["heel"], g["fore"]], [hr, mr], color="black", lw=2)
            ax.plot([g["heel"]], [hr], "ko", ms=6); ax.plot([g["fore"]], [mr], "k^", ms=7)
            ax.set_xlabel(f"新方式 {7.5 - (g['heel'] + g['fore']) / 2:+.2f}cm", fontsize=8)
        ax.set_title(f"{title}\n推定ずれ {est:+.2f}cm", fontsize=8)
        ax.set_xticks([0, 4, 8, 12, 15]); ax.set_yticks([])
    fig.suptitle("黄破線=中央(7.5)  白線=従来（触れただけの端も幅に含む） 黒線=新方式（各行の最大深さの30%以上を幅とする）", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    print(out_path)


if __name__ == "__main__":
    main(sys.argv[1])

