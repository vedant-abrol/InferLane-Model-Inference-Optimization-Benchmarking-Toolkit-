import pytest

from inferlane.analysis.parity import compare_outputs


def test_compare_outputs_passes_close_vectors():
    baseline = [1.0, 2.0, 3.0]
    candidate = [1.0, 2.0001, 3.0001]

    report = compare_outputs(baseline, candidate, atol=1e-3)

    assert report.passed
    assert report.max_abs_error < 1e-3
    assert report.cosine_similarity > 0.999


def test_compare_outputs_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        compare_outputs([1.0, 2.0], [1.0])
