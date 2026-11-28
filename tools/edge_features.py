"""行ごとに「その行の最大深さ×frac」を超える範囲の端を補間で求め、その中点を出す。
ピンが触れただけの浅い端を幅に含めないための方式（半値幅の考え方）。"""
from __future__ import annotations

import numpy as np

from explore_features import features as base_features


def row_edges(row: np.ndarray, frac: float) -> tuple[float, float] | None:
    depth = -row  # 正の値＝深い
    m = depth.max()
    if m <= 0.5:
        return None
    t = frac * m
    idx = np.where(depth >= t)[0]
    lo_i, hi_i = idx.min(), idx.max()
    # 外側のセルとの間で t を横切る位置を線形補間（1セル未満の精度）
    lo = float(lo_i)
    if lo_i > 0 and depth[lo_i] != depth[lo_i - 1]:
        lo = lo_i - (depth[lo_i] - t) / (depth[lo_i] - depth[lo_i - 1])
    hi = float(hi_i)
    if hi_i < len(depth) - 1 and depth[hi_i] != depth[hi_i + 1]:
        hi = hi_i + (depth[hi_i] - t) / (depth[hi_i] - depth[hi_i + 1])
    return lo, hi


def band_center(block: np.ndarray, r0: float, r1: float, frac: float) -> float | None:
    mids = []
    for r in range(int(round(r0)), int(round(r1)) + 1):
        e = row_edges(block[r], frac)
        if e:
            mids.append((e[0] + e[1]) / 2)
    return float(np.mean(mids)) if mids else None


def features(block: np.ndarray, frac: float) -> dict[str, float]:
    f = base_features(block)
    if not f:
        return {}
    back, length = f["back"], f["length"]
    heel = band_center(block, back - 0.2 * length, back, frac)
    fore = band_center(block, back - 0.75 * length, back - 0.65 * length, frac)
    if heel is None or fore is None:
        return {}
    return {**f, "heel": heel, "fore": fore}
