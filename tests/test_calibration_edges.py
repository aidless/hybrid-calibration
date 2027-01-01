"""边界测试：calibration.py 文档承诺的 binary 1-D 输入必须可用。

RED 证据（2026-12-04，补丁前）：
  compute_ece(y_true, np.array([0.2,0.8,0.7,0.1])) -> IndexError: tuple index out of range
根因：calibration.py:46 的 classless 分支直接取 y_prob.shape[1]，
     而 _get_confidence_accuracy 已在内部把 1-D 扩成 (n,2)。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration import compute_ece, compute_mce  # noqa: E402


def test_compute_ece_accepts_1d_binary():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.2, 0.8, 0.7, 0.1])
    ece = compute_ece(y_true, y_prob, n_bins=2)
    assert 0.0 <= ece <= 1.0


def test_compute_ece_1d_matches_2d_column_stack():
    y_true = np.array([0, 1, 1, 0, 1, 0])
    y_prob = np.array([0.2, 0.8, 0.7, 0.1, 0.55, 0.4])
    flat = compute_ece(y_true, y_prob, n_bins=5)
    wide = compute_ece(y_true, np.column_stack([1 - y_prob, y_prob]), n_bins=5)
    assert abs(flat - wide) < 1e-12


def test_compute_mce_accepts_1d_binary():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.2, 0.8, 0.7, 0.1])
    mce = compute_mce(y_true, y_prob, n_bins=2)
    assert 0.0 <= mce <= 1.0
