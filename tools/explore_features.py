"""調整あり/なしで足の横位置の特徴量がどう違うかを見る（探索用）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dataset import build  # noqa: E402

THR = -0.3


def features(block: np.ndarray) -> dict[str, float]:
    mask = block < THR
    lab, n = ndimage.label(mask)
    if n == 0:
        return {}
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= 4])
    rows = np.where(keep.any(axis=1))[0]
    if len(rows) == 0:
        return {}
    front, back = rows.min(), rows.max()
    length = back - front + 1

    def band_mid(r0: float, r1: float) -> tuple[float, float, float]:
        rr = [r for r in range(int(round(r0)), int(round(r1)) + 1) if keep[r].any()]
        lo = np.mean([np.where(keep[r])[0].min() for r in rr])
        hi = np.mean([np.where(keep[r])[0].max() for r in rr])
        return lo, hi, (lo + hi) / 2

    heel_lo, heel_hi, heel = band_mid(back - 0.2 * length, back)
    fore_lo, fore_hi, fore = band_mid(back - 0.75 * length, back - 0.65 * length)
    cols = np.arange(16)
    w = np.where(keep, -block, 0)
    centroid = float((w.sum(axis=0) * cols).sum() / w.sum())
    # 中足部(40-60%)の接触の偏り: 外側寄りの側を見る
    mid_lo, mid_hi, mid = band_mid(back - 0.6 * length, back - 0.4 * length)
    return dict(front=front, back=back, length=length, heel=heel, heel_lo=heel_lo, heel_hi=heel_hi,
                fore=fore, fore_lo=fore_lo, fore_hi=fore_hi, mid=mid, centroid=centroid)


def main() -> None:
    samples, _ = build()
    for foot in ("right", "left"):
        print(f"=== {foot} ===")
        for adj in (False, True):
            fs = [features(s.block) for s in samples if s.foot == foot and s.adjusted == adj]
            fs = [f for f in fs if f]
            keys = ["back", "length", "heel", "heel_lo", "heel_hi", "fore", "fore_lo", "fore_hi", "mid", "centroid"]
            print(f" adjusted={adj} n={len(fs)} " + " ".join(
                f"{k}={np.mean([f[k] for f in fs]):.2f}±{np.std([f[k] for f in fs]):.2f}" for k in keys))


if __name__ == "__main__":
    main()
