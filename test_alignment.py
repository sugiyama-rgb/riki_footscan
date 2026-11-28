"""自動位置調整（踵中央・前足中央の推定）のユニットテスト（TDD）"""
import numpy as np
import pytest
from scipy import ndimage

import grd_io
from alignment import estimate_alignment, transform_point
from foot_model import FootModel, _apply_operation

CENTER_COL = 7.5


def _make_foot(center_col: float = CENTER_COL) -> np.ndarray:
    """人工の足型（32×16、値は0〜-15mm）。踵・前足は中央、中足部は外側（高い列側）だけ浅く接地。"""
    shape = np.zeros((32, 16))
    shape[24:31, 5:11] = 13.0   # 踵 幅6
    shape[16:24, 8:11] = 4.0    # 中足部 外側だけ（土踏まずは浮いている）
    shape[8:16, 3:12] = 11.0    # 前足 幅9
    shape[5:8, 4:10] = 5.0      # 足趾
    soft = ndimage.gaussian_filter(shape, sigma=0.7)
    # 前足の中心を 7.5 にそろえる（前足は 3〜11 の中心 7.0 なので +0.5）
    soft[8:16] = ndimage.shift(soft[8:16], (0, 0.5), order=1, mode="constant")
    block = -soft
    block[block > -0.3] = 0.0
    if center_col != CENTER_COL:
        block = ndimage.shift(block, (0, center_col - CENTER_COL), order=1, mode="constant")
        block[block > -0.3] = 0.0
    return block


def _grid_with(block: np.ndarray, foot: str) -> np.ndarray:
    grid = np.zeros((grd_io.GRID_ROWS, grd_io.GRID_COLS))
    grid[grd_io.LEFT_ROWS if foot == "left" else grd_io.RIGHT_ROWS] = block
    return grid


def _apply(block: np.ndarray, dx: float, angle: float) -> np.ndarray:
    grid = _apply_operation(_grid_with(block, "right"), "position_adjust",
                            {"foot": "right", "dx_cm": dx, "dy_cm": 0.0, "angle_deg": angle})
    return grid[grd_io.RIGHT_ROWS]


# ─────────────── 横ずれ ───────────────

def test_centered_foot_needs_no_shift():
    est = estimate_alignment(_make_foot())
    assert est.ok
    assert est.dx_cm == pytest.approx(0.0, abs=0.15)
    assert est.angle_deg == 0.0


@pytest.mark.parametrize("offset", [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
def test_shifted_foot_is_moved_back(offset):
    est = estimate_alignment(_make_foot(CENTER_COL + offset))
    assert est.dx_cm == pytest.approx(-offset, abs=0.15)


def test_dx_is_rounded_to_one_decimal():
    est = estimate_alignment(_make_foot(CENTER_COL + 0.37))
    assert est.dx_cm == round(est.dx_cm, 1)


# ─────────────── 浅い反応（触れただけのピン） ───────────────

@pytest.mark.parametrize("side", ["low", "high", "both"])
def test_shallow_fringe_does_not_move_estimate(side):
    block = _make_foot()
    base = estimate_alignment(block).dx_cm
    fringe = block.copy()
    for r in range(32):
        idx = np.where(block[r] < 0)[0]
        if len(idx) == 0:
            continue
        if side in ("low", "both") and idx.min() > 0:
            fringe[r, idx.min() - 1] = -1.0
        if side in ("high", "both") and idx.max() < 15:
            fringe[r, idx.max() + 1] = -1.0
    assert estimate_alignment(fringe).dx_cm == pytest.approx(base, abs=0.1)


def test_isolated_noise_pin_is_ignored():
    block = _make_foot()
    block[20, 0] = -15.0
    assert estimate_alignment(block).dx_cm == pytest.approx(0.0, abs=0.15)


# ─────────────── 回旋 ───────────────

def test_small_rotation_is_not_proposed():
    rotated = _apply(_make_foot(), 0.0, 3.0)
    est = estimate_alignment(rotated)
    assert est.angle_deg == 0.0


def test_large_rotation_is_proposed_and_undoes_it():
    rotated = _apply(_make_foot(), 0.0, 9.0)
    est = estimate_alignment(rotated)
    assert est.angle_deg == pytest.approx(-9.0, abs=2.0)
    corrected = _apply(rotated, est.dx_cm, est.angle_deg)
    again = estimate_alignment(corrected)
    assert again.angle_deg == 0.0
    assert again.dx_cm == pytest.approx(0.0, abs=0.3)


def test_angle_is_clipped_to_input_range():
    rotated = _apply(_make_foot(), 0.0, 25.0)
    est = estimate_alignment(rotated)
    assert abs(est.angle_deg) <= 15.0


# ─────────────── 推定できないとき ───────────────

def test_empty_block_is_not_ok():
    est = estimate_alignment(np.zeros((32, 16)))
    assert not est.ok
    assert est.reason


def test_tiny_contact_is_not_ok():
    block = np.zeros((32, 16))
    block[28:30, 7:9] = -10.0
    assert not estimate_alignment(block).ok


def test_foot_cut_at_frame_edge_lowers_confidence():
    est = estimate_alignment(_make_foot(CENTER_COL - 5.0))
    assert not est.ok
    assert "端" in est.reason


def test_shallow_pins_touching_frame_edge_do_not_lower_confidence():
    block = _make_foot()
    block[10:14, 0:3] = -1.0   # 前足の外側に、浅いピンが枠の端まで触れている
    est = estimate_alignment(block)
    assert est.ok
    assert est.reason == ""


def test_shift_is_clipped_to_input_range():
    est = estimate_alignment(_make_foot(CENTER_COL + 4.0))
    assert abs(est.dx_cm) <= 3.0
    assert not est.ok


# ─────────────── 点の変換（マーカー表示用） ───────────────

@pytest.mark.parametrize("dx,dy,angle", [(2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (1.0, 0.0, 8.0), (-1.0, 1.0, -10.0)])
def test_transform_point_matches_position_adjust(dx, dy, angle):
    block = np.zeros((32, 16))
    block[12, 6] = -10.0
    moved = _apply_operation(_grid_with(block, "right"), "position_adjust",
                             {"foot": "right", "dx_cm": dx, "dy_cm": dy, "angle_deg": angle})[grd_io.RIGHT_ROWS]
    w = -moved
    rr, cc = np.indices(w.shape)
    actual = ((w * rr).sum() / w.sum(), (w * cc).sum() / w.sum())
    expected = transform_point((12.0, 6.0), dx, dy, angle)
    assert expected[0] == pytest.approx(actual[0], abs=0.3)
    assert expected[1] == pytest.approx(actual[1], abs=0.3)


# ─────────────── FootModel: 位置調整より前のグリッド ───────────────

def _model_with(block: np.ndarray) -> FootModel:
    grid = np.zeros((grd_io.GRID_ROWS, grd_io.GRID_COLS))
    grid[grd_io.RIGHT_ROWS] = block
    grid[grd_io.LEFT_ROWS] = np.fliplr(block)
    return FootModel(grd_io.GrdData(grid=grid, patient=grd_io.PatientInfo(), raw_meta_lines=[]))


def test_pre_position_block_ignores_existing_position_adjust():
    block = _make_foot(CENTER_COL - 1.0)
    model = _model_with(block)
    model.apply_position_adjust("right", 1.0, 0.0, 0.0)
    np.testing.assert_allclose(model.pre_position_block("right"), block)


def test_estimate_is_stable_after_applying_it():
    model = _model_with(_make_foot(CENTER_COL - 1.0))
    first = estimate_alignment(model.pre_position_block("right"))
    model.apply_position_adjust("right", first.dx_cm, 0.0, first.angle_deg)
    second = estimate_alignment(model.pre_position_block("right"))
    assert second.dx_cm == first.dx_cm


def test_pre_position_block_keeps_layers_before_position_adjust():
    block = _make_foot()
    model = _model_with(block)
    mask = np.zeros((32, 16), dtype=bool)
    mask[20, 9] = True
    model.erase_cells("right", mask)
    model.apply_position_adjust("right", 1.0, 0.0, 0.0)
    assert model.pre_position_block("right")[20, 9] == 0.0


def test_left_foot_estimate_works_on_mirrored_block():
    model = _model_with(_make_foot(CENTER_COL - 1.0))
    est = estimate_alignment(model.pre_position_block("left"))
    # 左足ブロックは右足の鏡像なので、ずれも逆向き
    assert est.dx_cm == pytest.approx(-1.0, abs=0.15)
