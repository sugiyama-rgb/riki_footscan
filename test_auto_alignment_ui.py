"""自動位置調整の画面（自動推定ボタン・0.5cmボタン・マーカー・結果表示）のテスト"""
import numpy as np
import pytest

import grd_io
from alignment import AlignmentEstimate
from foot_model import FootModel
from main import _format_alignment_result
from test_alignment import CENTER_COL, _make_foot


@pytest.fixture(scope="module")
def qapp():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _model(right_offset: float, left_offset: float) -> FootModel:
    grid = np.zeros((grd_io.GRID_ROWS, grd_io.GRID_COLS))
    grid[grd_io.RIGHT_ROWS] = _make_foot(CENTER_COL + right_offset)
    grid[grd_io.LEFT_ROWS] = np.fliplr(_make_foot(CENTER_COL - left_offset))
    return FootModel(grd_io.GrdData(grid=grid, patient=grd_io.PatientInfo(), raw_meta_lines=[]))


@pytest.fixture(autouse=True)
def no_modal_dialogs(monkeypatch):
    """想定外の確認ダイアログが出たら、画面が止まって待ち続けるのではなくテストを失敗させる"""
    from PyQt6.QtWidgets import QMessageBox

    def fail(*args, **kwargs):
        raise AssertionError(f"想定外のダイアログ: {args[2] if len(args) > 2 else args}")
    for name in ("question", "information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, fail)


@pytest.fixture
def win(qapp):
    from main import MainWindow
    w = MainWindow()
    w._model = _model(right_offset=-1.0, left_offset=+0.5)  # 右足は左へ1cm、左足は右へ0.5cmずれている
    w._refresh_heatmaps()
    return w


def test_auto_estimate_fills_inputs_for_target_foot_without_applying(win):
    win._set_target_foot("right")
    win._run_auto_alignment()
    assert win._pos_dx.value() == pytest.approx(1.0, abs=0.15)
    assert win._model.current_position_adjust("right") == (0.0, 0.0, 0.0)  # 適用はしない


def test_switching_foot_fills_that_foots_estimate(win):
    win._set_target_foot("right")
    win._run_auto_alignment()
    win._set_target_foot("left")
    assert win._pos_dx.value() == pytest.approx(-0.5, abs=0.15)


def test_result_label_shows_both_feet(win):
    win._run_auto_alignment()
    text = win._align_result_label.text()
    assert "左足" in text and "右足" in text


def test_markers_shown_on_both_feet_and_follow_applied_adjustment(win):
    win._set_target_foot("right")
    win._run_auto_alignment()
    before = win._hm_right._alignment_marker
    assert before is not None and win._hm_left._alignment_marker is not None
    win._apply_position_adjust()
    (_, heel_c), (_, fore_c) = win._hm_right._alignment_marker
    assert (heel_c + fore_c) / 2 == pytest.approx(CENTER_COL, abs=0.2)


def test_estimate_unchanged_after_applying(win):
    win._set_target_foot("right")
    win._run_auto_alignment()
    first = win._align_estimates["right"].dx_cm
    win._apply_position_adjust()
    assert win._align_estimates["right"].dx_cm == first


def test_markers_hidden_on_other_tabs(win):
    win._run_auto_alignment()
    win._tabs.setCurrentIndex(1)
    assert win._hm_right._alignment_marker is None
    win._tabs.setCurrentIndex(0)
    assert win._hm_right._alignment_marker is not None


def test_apply_both_is_checked_by_default(win):
    assert win._pos_apply_both.isChecked()


def test_apply_both_applies_each_foots_own_estimate(win):
    win._set_target_foot("right")
    win._run_auto_alignment()
    win._apply_position_adjust()
    assert win._model.current_position_adjust("right")[0] == pytest.approx(1.0, abs=0.15)
    assert win._model.current_position_adjust("left")[0] == pytest.approx(-0.5, abs=0.15)


def test_apply_both_uses_edited_value_for_target_foot(win):
    win._set_target_foot("right")
    win._run_auto_alignment()
    win._pos_dx.setValue(0.8)   # 対象足は手で微調整した値
    win._apply_position_adjust()
    assert win._model.current_position_adjust("right")[0] == pytest.approx(0.8)
    assert win._model.current_position_adjust("left")[0] == pytest.approx(-0.5, abs=0.15)


def test_apply_both_unchecked_applies_target_only(win):
    win._set_target_foot("right")
    win._run_auto_alignment()
    win._pos_apply_both.setChecked(False)
    win._apply_position_adjust()
    assert win._model.current_position_adjust("left") == (0.0, 0.0, 0.0)


def test_apply_both_without_estimate_applies_target_only(win):
    win._set_target_foot("right")
    win._pos_dx.setValue(1.0)
    win._apply_position_adjust()
    assert win._model.current_position_adjust("right")[0] == pytest.approx(1.0)
    assert win._model.current_position_adjust("left") == (0.0, 0.0, 0.0)


def test_apply_both_keeps_other_foots_forward_backward(win):
    win._model.apply_position_adjust("left", 0.0, -1.0, 0.0)   # つま先側へ1cm（踵が枠外に出ない向き）
    win._set_target_foot("right")
    win._run_auto_alignment()
    win._apply_position_adjust()
    assert win._model.current_position_adjust("left")[1] == pytest.approx(-1.0)


def test_half_cm_nudge(win):
    win._set_target_foot("left")
    win._nudge_position(+0.5)
    win._nudge_position(+0.5)
    win._nudge_position(+0.5)
    assert win._model.current_position_adjust("left")[0] == pytest.approx(1.5)


def test_format_result_texts():
    ok = AlignmentEstimate(0.5, 0.0, (28, 7), (12, 7), 1.0, "")
    none = AlignmentEstimate(0.0, 0.0, (28, 7), (12, 7), 1.0, "")
    rot = AlignmentEstimate(-1.2, 7.5, (28, 7), (12, 7), 1.0, "")
    bad = AlignmentEstimate(0.0, 0.0, None, None, 0.0, "接触が少なすぎるため推定できません")
    assert _format_alignment_result({"left": ok, "right": none}) == "推定: 左足: 右へ0.5cm／右足: ずれなし"
    assert "左へ1.2cm・角度+7.5°" in _format_alignment_result({"right": rot})
    assert "推定できません" in _format_alignment_result({"left": bad})
    assert _format_alignment_result({}) == ""
