import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from lbm_ai.plotting import save_heatmap


def test_save_heatmap_writes_non_empty_png(tmp_path):
    """save_heatmap writes a non-empty PNG file for a small field."""
    field = np.array([[1.0, 2.0], [3.0, 4.0]])               # small 2x2 field to plot
    output = tmp_path / "field.png"                           # output path in the pytest tmp dir
    save_heatmap(field, output, "Test field", "value")       # save the heatmap
    assert output.is_file()                                  # the PNG was created
    assert output.stat().st_size > 0                         # and is not empty
