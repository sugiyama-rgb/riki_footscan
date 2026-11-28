"""人の判断（dx=0 / +1）をどの横位置の基準で一番よく再現できるかを比べる（交差検証）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_dataset import build  # noqa: E402
from explore_features import features  # noqa: E402

MEDIAL_DIR = {"right": -1, "left": +1}  # 内側に向かう列方向（実データの中足部・前足部の偏りから判定）


def candidates(f: dict[str, float], foot: str) -> dict[str, float]:
    md = MEDIAL_DIR[foot]
    medial_edge = f["fore_lo"] if md < 0 else f["fore_hi"]
    width = f["fore_hi"] - f["fore_lo"]
    met2 = {r: medial_edge - md * r * width for r in (0.3, 0.35, 0.4)}
    out = {"heel": f["heel"], "fore": f["fore"], "centroid": f["centroid"], "mid": f["mid"]}
    for r, m in met2.items():
        out[f"met2_{r}"] = m
        out[f"heel+met2_{r}"] = (f["heel"] + m) / 2
    return out


def cv_accuracy(x: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0) -> tuple[float, float]:
    """閾値1個のルール（x < t なら +1）を k分割交差検証。戻り値 (正解率, 閾値の平均)"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    folds = np.array_split(idx, k)
    accs, ts = [], []
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        grid = np.linspace(x[train].min(), x[train].max(), 400)
        best = max(grid, key=lambda t: ((x[train] < t) == y[train]).mean())
        ts.append(best)
        accs.append(((x[test] < best) == y[test]).mean())
    return float(np.mean(accs)), float(np.mean(ts))


def main() -> None:
    samples, _ = build()
    rows = []
    for s in samples:
        f = features(s.block)
        if not f or s.dx_cm not in (0.0, 1.0):
            continue
        rows.append((s.foot, s.dx_cm == 1.0, candidates(f, s.foot)))
    for foot in ("right", "left"):
        sub = [(y, c) for ft, y, c in rows if ft == foot]
        y = np.array([a for a, _ in sub])
        print(f"=== {foot} n={len(sub)} 調整率={y.mean():.2f}（常に0と答えた場合の正解率={1 - y.mean():.2f}）")
        for key in sub[0][1]:
            x = np.array([c[key] for _, c in sub])
            acc, t = cv_accuracy(x, y)
            print(f"  {key:16s} 正解率={acc:.3f} 閾値={t:.2f}")


if __name__ == "__main__":
    main()
