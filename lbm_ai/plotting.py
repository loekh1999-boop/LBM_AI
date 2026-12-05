"""Generic plot helpers. matplotlib is an optional dependency, imported lazily
with the headless Agg backend inside each function (only needed with --plot)."""

import numpy as np


def save_heatmap(field, path, title, label, cmap="viridis"):
    """Save a cell-colored PNG of a (ny, nx) field."""
    import matplotlib
    matplotlib.use("Agg")  # headless: save files instead of showing a window
    import matplotlib.pyplot as plt

    field = np.asarray(field)
    ny, nx = field.shape
    fig, ax = plt.subplots(figsize=(6, 5))
    mesh = ax.pcolormesh(
        np.arange(nx + 1) - 0.5,
        np.arange(ny + 1) - 0.5,
        field,
        shading="flat",
        cmap=cmap,
    )
    fig.colorbar(mesh, ax=ax, label=label)
    ax.set(title=title, xlabel="x", ylabel="y")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_profile(y_values, x_values, path, title, xlabel, ylabel):
    """Save a line-plot PNG of x_values against y_values (e.g. a centerline profile)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(x_values, y_values, "o-")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_history(history, keys, path, title, xlabel="step"):
    """Save a PNG plotting the given diagnostic keys of a history (list of row dicts) vs step."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [row["step"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in keys:
        ax.plot(steps, [row[key] for row in history], label=key)
    ax.set(title=title, xlabel=xlabel, ylabel="")
    ax.legend()
    ax.grid(True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
