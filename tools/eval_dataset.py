"""自動位置調整の評価用データセット構築（読み取りのみ）。

加工前GRD × 加工後GRD × .edit.json を stem 完全一致で紐づけ、
全レイヤーのリプレイ結果が加工後GRDと一致するペアだけを残す。
各足について「位置調整より前のレイヤーを畳み込んだブロック」と人の位置調整値を返す。
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import grd_io  # noqa: E402
from foot_model import _apply_operation  # noqa: E402

DEFAULT_ORIGINAL_DIR = Path("H:/共有ドライブ/営業・業務/計測データ/杉山/加工前データ")
DEFAULT_EDITED_DIR = Path("H:/共有ドライブ/営業・業務/計測データ/杉山/加工後データ")


@dataclass(frozen=True)
class FootSample:
    stem: str
    foot: str              # "left" | "right"
    block: np.ndarray      # (32, 16) 位置調整より前のレイヤーを畳み込んだもの
    dx_cm: float           # 人が入れた値（調整なしは0）
    angle_deg: float
    adjusted: bool


@dataclass(frozen=True)
class BuildReport:
    pairs: int
    replay_mismatch: int
    reopened: int
    duplicates: int
    kept: int


def _params_from_json(params: dict) -> dict:
    out: dict = {}
    for key, value in params.items():
        if isinstance(value, list):
            arr = np.array(value)
            out[key] = arr.astype(bool) if arr.dtype == bool else arr
        else:
            out[key] = value
    return out


def _fold(base: np.ndarray, layers: list[dict]) -> np.ndarray:
    grid = base.copy()
    for layer in layers:
        if layer.get("enabled", True):
            grid = _apply_operation(grid, layer["operation"], _params_from_json(layer["params"]), base_grid=base)
    return grid


def build(original_dir: Path = DEFAULT_ORIGINAL_DIR,
          edited_dir: Path = DEFAULT_EDITED_DIR) -> tuple[list[FootSample], BuildReport]:
    originals = {p.stem: p for p in original_dir.glob("*.grd")}
    edited_grids = {p.stem: p for p in edited_dir.glob("*.grd")}
    jsons = {p.name[: -len(".edit.json")]: p for p in edited_dir.glob("*.edit.json")}
    stems = sorted(set(originals) & set(edited_grids) & set(jsons))

    loaded: list[tuple[str, np.ndarray, list[dict]]] = []
    replay_mismatch = 0
    for stem in stems:
        base = grd_io.load(str(originals[stem])).grid
        edited = grd_io.load(str(edited_grids[stem])).grid
        layers = json.loads(jsons[stem].read_text(encoding="utf-8")).get("layers", [])
        if not np.allclose(_fold(base, layers), edited, atol=1e-5):
            replay_mismatch += 1
            continue
        loaded.append((stem, base, layers))

    # 上書き済みファイルを開き直した例: 元データが他の加工後データと一致する
    def _hash(grid: np.ndarray) -> str:
        return hashlib.sha1(np.round(grid, 4).tobytes()).hexdigest()

    edited_hash_stems: dict[str, set[str]] = {}
    for s, p in edited_grids.items():
        edited_hash_stems.setdefault(_hash(grd_io.load(str(p)).grid), set()).add(s)
    reopened = 0
    by_hash: dict[str, tuple[str, np.ndarray, list[dict]]] = {}
    duplicates = 0
    for item in loaded:  # stem はタイムスタンプ始まりなので昇順＝古い順。後勝ちで最新を残す
        h = _hash(item[1])
        if edited_hash_stems.get(h, set()) - {item[0]}:
            reopened += 1
            continue
        if h in by_hash:
            duplicates += 1
        by_hash[h] = item

    samples: list[FootSample] = []
    for stem, base, layers in by_hash.values():
        for foot, sl in (("right", grd_io.RIGHT_ROWS), ("left", grd_io.LEFT_ROWS)):
            idx = next((i for i, l in enumerate(layers)
                        if l["operation"] == "position_adjust" and l["params"]["foot"] == foot
                        and l.get("enabled", True)), None)
            before = layers if idx is None else layers[:idx]
            block = _fold(base, before)[sl].copy()
            if idx is None:
                dx, ang = 0.0, 0.0
            else:
                p = layers[idx]["params"]
                dx, ang = float(p.get("dx_cm", 0.0)), float(p.get("angle_deg", 0.0))
            samples.append(FootSample(stem, foot, block, dx, ang, idx is not None))

    report = BuildReport(len(stems), replay_mismatch, reopened, duplicates, len(by_hash))
    return samples, report


if __name__ == "__main__":
    s, r = build()
    print(r)
    adj = [x for x in s if x.adjusted]
    print(f"足サンプル {len(s)} / 調整あり {len(adj)}")
    vals, counts = np.unique([x.dx_cm for x in s], return_counts=True)
    print("dx分布:", dict(zip(vals.tolist(), counts.tolist())))
