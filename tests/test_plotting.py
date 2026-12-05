import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from matplotlib.axes import Axes

from lbm_ai.plotting import save_heatmap


def test_save_heatmap_maps_each_field_value_to_a_grid_cell(tmp_path, monkeypatch):
    field = np.array([[1.0, 2.0], [3.0, 4.0]])
    captured = []
    pcolormesh = Axes.pcolormesh

    def capture_pcolormesh(ax, *args, **kwargs):
        captured.append((args, kwargs))
        return pcolormesh(ax, *args, **kwargs)

    monkeypatch.setattr(Axes, "pcolormesh", capture_pcolormesh)
    output = tmp_path / "field.png"

    save_heatmap(field, output, "Test field", "value")

    args, kwargs = captured[0]
    x_edges, y_edges, plotted_field = args
    np.testing.assert_array_equal(x_edges, [-0.5, 0.5, 1.5])
    np.testing.assert_array_equal(y_edges, [-0.5, 0.5, 1.5])
    np.testing.assert_array_equal(plotted_field, field)
    assert kwargs["shading"] == "flat"
    assert output.is_file()
    assert output.stat().st_size > 0
