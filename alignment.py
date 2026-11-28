"""自動位置調整: 足ブロック（32×16）から踵中央と前足中央を推定し、位置調整の提案値を出す。

考え方（2026-11 実データ464件の評価にもとづく）:
- 足を区域に分け、土踏まずが浮く中足部は使わず、後足部（踵）と前足部の帯だけを見る
- 区域ごとに「その区域の最大深さ×割合」以上の範囲を足の幅とする。ピンが触れただけの浅い端は
  幅に含めないので、浅い反応が片側だけに出ても中心が引っ張られない
- 端は外側のセルとの間を線形補間して、1cm未満の精度で出す
- 1cm格子では第2中足骨は直接写らないため、前足の幅の中央で代用する
- 回旋は控えめにする（小さい角度は推定誤差と区別できないため、5°以上のときだけ提案）
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

CONTACT_MM = -0.3           # これより深いセルを接触とみなす（ノイズ除去の閾値と同じ）
MIN_COMPONENT_CELLS = 4     # これより小さい接触のかたまりは孤立ノイズとして無視
MIN_CONTACT_CELLS = 30      # 接触がこれ未満なら推定しない
MIN_FOOT_ROWS = 12          # 足長（行数）がこれ未満なら推定しない
HEEL_ZONE = (0.0, 0.2)      # 踵側から足長の何割までを後足部の帯とするか
FORE_ZONE = (0.65, 0.75)    # 前足部（中足骨頭付近）の帯
HEEL_FRAC = 0.5             # 後足部: 区域の最大深さの何割以上を足の幅とするか
FORE_FRAC = 0.3             # 前足部: 外側縁は荷重が軽いことがあるので低めにする
MIN_ANGLE_DEG = 5.0         # これ未満の回旋は提案しない
MAX_ANGLE_DEG = 15.0        # 角度入力欄の範囲
MAX_SHIFT_CM = 3.0          # 左右入力欄の範囲
OK_CONFIDENCE = 0.5


@dataclass(frozen=True)
class AlignmentEstimate:
    dx_cm: float
    angle_deg: float
    heel_rc: tuple[float, float] | None   # 推定した踵中央（位置調整前のブロック座標）
    fore_rc: tuple[float, float] | None   # 推定した前足中央
    confidence: float                     # 0〜1。OK_CONFIDENCE 以上なら提案する
    reason: str                           # 提案しない／注意が必要な理由（問題なければ空）

    @property
    def ok(self) -> bool:
        return self.confidence >= OK_CONFIDENCE


def _failed(reason: str) -> AlignmentEstimate:
    return AlignmentEstimate(0.0, 0.0, None, None, 0.0, reason)


def _contact_mask(block: np.ndarray) -> np.ndarray:
    mask = block < CONTACT_MM
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    keep_ids = [i + 1 for i, size in enumerate(sizes) if size >= MIN_COMPONENT_CELLS]
    # ハイアーチでは踵と前足が別のかたまりになるので、最大成分だけでなく一定以上の全成分を残す
    return np.isin(labels, keep_ids)


def _edge(depth: np.ndarray, i: int, j: int, t: float) -> float:
    """セル i（t 以上）と外側のセル j の間で、深さが t を横切る位置を線形補間する。"""
    if not 0 <= j < len(depth) or depth[i] == depth[j]:
        return float(i)
    return i + (j - i) * (depth[i] - t) / (depth[i] - depth[j])


@dataclass(frozen=True)
class _ZoneCenter:
    row: float
    col: float
    cut_at_frame: bool   # 幅とみなした範囲が枠の端の列に達している（足が切れて中心がずれる恐れ）


def _zone_center(depth: np.ndarray, rows: range, frac: float) -> _ZoneCenter | None:
    """区域内の各行で、区域最大深さ×frac 以上の範囲の中点を出し、その平均を返す。"""
    zone = depth[rows.start:rows.stop]
    if zone.size == 0 or zone.max() <= 0:
        return None
    t = frac * zone.max()
    last_col = depth.shape[1] - 1
    rs, mids, cut = [], [], False
    for r in rows:
        idx = np.where(depth[r] >= t)[0]
        if len(idx) == 0:
            continue
        lo, hi = idx.min(), idx.max()
        cut = cut or lo == 0 or hi == last_col
        mids.append((_edge(depth[r], lo, lo - 1, t) + _edge(depth[r], hi, hi + 1, t)) / 2)
        rs.append(r)
    if not mids:
        return None
    return _ZoneCenter(float(np.mean(rs)), float(np.mean(mids)), cut)


def _zone_rows(back: int, length: int, zone: tuple[float, float]) -> range:
    first = int(round(back - zone[1] * length))
    last = int(round(back - zone[0] * length))
    return range(max(first, 0), last + 1)


def estimate_alignment(block: np.ndarray) -> AlignmentEstimate:
    """位置調整前の足ブロックから、左右オフセット(cm)と角度(°)の提案値を出す。
    値は位置調整レイヤーにそのまま入れる絶対値（回転中心は踵側最終行・幅中央）。"""
    n_rows, n_cols = block.shape
    contact = _contact_mask(block)
    if contact.sum() < MIN_CONTACT_CELLS:
        return _failed("接触が少なすぎるため推定できません")
    rows = np.where(contact.any(axis=1))[0]
    front, back = int(rows.min()), int(rows.max())
    length = back - front + 1
    if length < MIN_FOOT_ROWS:
        return _failed("足長が短すぎるため推定できません")

    depth = np.where(contact, -block, 0.0)
    heel = _zone_center(depth, _zone_rows(back, length, HEEL_ZONE), HEEL_FRAC)
    fore = _zone_center(depth, _zone_rows(back, length, FORE_ZONE), FORE_FRAC)
    if heel is None or fore is None:
        return _failed("踵または前足の接触が見つからないため推定できません")

    hr, hc, fr, fc = heel.row, heel.col, fore.row, fore.col
    center_r, center_c = n_rows - 1, (n_cols - 1) / 2.0
    theta = math.degrees(math.atan2(fc - hc, hr - fr))
    reasons: list[str] = []
    confidence = 1.0

    if abs(theta) < MIN_ANGLE_DEG:
        angle = 0.0
        # 回旋しないときは踵中央と前足中央の中点を中央線に合わせる
        dx = center_c - (hc + fc) / 2
    else:
        if abs(theta) > MAX_ANGLE_DEG:
            reasons.append(f"足の傾きが{MAX_ANGLE_DEG:g}°を超えています")
            confidence = min(confidence, 0.4)
        angle = float(np.clip(theta, -MAX_ANGLE_DEG, MAX_ANGLE_DEG))
        # 回転後に踵中央が中央線に乗る平行移動量（foot_model の position_adjust の写像から逆算）
        a = math.radians(angle)
        dx = -(math.sin(a) * (hr - center_r) + math.cos(a) * (hc - center_c))

    if abs(dx) > MAX_SHIFT_CM:
        reasons.append(f"ずれが±{MAX_SHIFT_CM:g}cmを超えています")
        confidence = min(confidence, 0.4)
        dx = float(np.clip(dx, -MAX_SHIFT_CM, MAX_SHIFT_CM))
    if heel.cut_at_frame or fore.cut_at_frame:
        reasons.append("足が枠の端で切れている可能性があります")
        confidence = min(confidence, 0.4)

    return AlignmentEstimate(
        dx_cm=round(dx, 1) + 0.0,
        angle_deg=round(angle, 1) + 0.0,
        heel_rc=(hr, hc),
        fore_rc=(fr, fc),
        confidence=confidence,
        reason="、".join(reasons),
    )


def transform_point(rc: tuple[float, float], dx_cm: float, dy_cm: float, angle_deg: float,
                    shape: tuple[int, int] = (32, 16)) -> tuple[float, float]:
    """位置調整前のブロック座標の点が、位置調整（foot_model の position_adjust）後にどこへ移るか。
    o = c + s + F·(i − c)、c=(最終行, 幅中央)、s=(dy, dx)、F は (行, 列) 座標系の回転。"""
    c_r, c_c = shape[0] - 1, (shape[1] - 1) / 2.0
    a = math.radians(angle_deg)
    cos_a, sin_a = math.cos(a), math.sin(a)
    vr, vc = rc[0] - c_r, rc[1] - c_c
    return (c_r + dy_cm + cos_a * vr - sin_a * vc,
            c_c + dx_cm + sin_a * vr + cos_a * vc)
