"""仮説: 人は左右の足どうしの横位置をそろえている。
左右の差 d から「なし / 右を+1 / 左を+1」の3択を再現できるかを交差検証で調べる。"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dataset import build  # noqa: E402
from eval_rules import candidates  # noqa: E402
from explore_features import features  # noqa: E402


def label(r: float, l: float) -> int:
    """0=なし, 1=右を動かした, 2=左を動かした, -1=対象外"""
    if r == 0 and l == 0:
        return 0
    if r == 1 and l == 0:
        return 1
    if r == 0 and l == 1:
        return 2
    return -1


def predict(d: np.ndarray, t_lo: float, t_hi: float) -> np.ndarray:
    # d = 右の位置 − 左の位置（同じ列座標）。右が左より小さい(左寄り)なら右を+1、大きければ左を+1
    return np.where(d < t_lo, 1, np.where(d > t_hi, 2, 0))


def cv(d: np.ndarray, y: np.ndarray, k: int = 5) -> tuple[float, float, float]:
    idx = np.random.default_rng(0).permutation(len(d))
    folds = np.array_split(idx, k)
    accs, los, his = [], [], []
    grid = np.linspace(-2, 2, 81)
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        best = max(((a, b) for a in grid for b in grid if a <= b),
                   key=lambda ab: (predict(d[tr], *ab) == y[tr]).mean())
        los.append(best[0]); his.append(best[1])
        accs.append((predict(d[te], *best) == y[te]).mean())
    return float(np.mean(accs)), float(np.mean(los)), float(np.mean(his))


def main() -> None:
    samples, _ = build()
    by: dict[str, dict] = defaultdict(dict)
    for s in samples:
        by[s.stem][s.foot] = s
    rows = []
    for stem, v in by.items():
        y = label(v["right"].dx_cm, v["left"].dx_cm)
        fr, fl = features(v["right"].block), features(v["left"].block)
        if y < 0 or not fr or not fl:
            continue
        rows.append((y, candidates(fr, "right"), candidates(fl, "left")))
    y = np.array([r[0] for r in rows])
    print(f"n={len(rows)} なし={np.mean(y == 0):.2f} 右={np.mean(y == 1):.2f} 左={np.mean(y == 2):.2f}")
    for key in rows[0][1]:
        same = np.array([cr[key] - cl[key] for _, cr, cl in rows])
        mirror = np.array([cr[key] - (15 - cl[key]) for _, cr, cl in rows])
        a1, lo1, hi1 = cv(same, y)
        a2, lo2, hi2 = cv(mirror, y)
        print(f"  {key:16s} 同じ列で比較={a1:.3f} [{lo1:+.2f},{hi1:+.2f}]  鏡像で比較={a2:.3f} [{lo2:+.2f},{hi2:+.2f}]")


if __name__ == "__main__":
    main()
