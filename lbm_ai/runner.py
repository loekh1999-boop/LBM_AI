"""Runner: executes a case module end-to-end and writes history, config, intermediate
snapshot plots and the final-state dump to a fresh timestamped output directory."""
import csv
import json
import os
import time

import numpy as np


def _format_log_value(value):
    """Format a logged history value: scientific notation for numbers, str() otherwise."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{value:.6e}"
    return str(value)


def _unique_outdir(base):
    outdir = os.path.join(base, time.strftime("%Y%m%d-%H%M%S"))
    suffix = 1
    while os.path.exists(outdir):
        outdir = os.path.join(base, time.strftime("%Y%m%d-%H%M%S") + f"-{suffix}")
        suffix += 1
    os.makedirs(outdir)
    return outdir


def run_case(case, cfg):
    """Build the simulation from a case module, run cfg.steps, record diagnostics,
    write intermediate snapshots as plots only, dump the full state once at the
    final step. Returns (sim, history, snapshots)."""
    sim = case.build(cfg)  # build the case's simulation from its Config
    outdir = _unique_outdir(cfg.outdir)  # fresh timestamped output directory
    snapshot_every = getattr(cfg, "snapshot_every", None)  # optional intermediate-snapshot cadence
    history, snapshots = [], {"step": []}  # history rows; snapshots now hold the final frame only
    for step in range(0, cfg.steps + 1):  # step 0 through the final step inclusive
        if step > 0:  # nothing to advance before the first observation
            sim.step()                                # collide -> revert solids -> stream -> boundaries
        if step == 0 or step % cfg.log_every == 0 or step == cfg.steps:  # logging schedule
            row = {"step": step, **case.diagnostics(sim)}  # diagnostics row for this step
            history.append(row)  # keep the row for history.csv
            print("  ".join(f"{k}={_format_log_value(v)}" for k, v in row.items()))  # console log line
        if cfg.plot and hasattr(case, "plot_snapshot") and step != cfg.steps \
                and (step == 0 or (snapshot_every and step % snapshot_every == 0)):
            case.plot_snapshot(sim, step, outdir)  # intermediate step: PNG plots only, no field dumps
    if hasattr(case, "snapshot"):  # the single full field capture happens at the final step
        snapshots["step"].append(cfg.steps)  # record the final step index
        for name, arr in case.snapshot(sim).items():  # derived fields of the final state
            snapshots.setdefault(name, []).append(np.asarray(arr))  # store the single final frame
    with open(os.path.join(outdir, "history.csv"), "w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=history[0].keys()).writerows(history)
    with open(os.path.join(outdir, "config.json"), "w") as fh:
        json.dump(vars(cfg), fh, indent=2, default=str)
    np.savez(os.path.join(outdir, "final.npz"), f=sim.f)
    if snapshots["step"]:
        np.savez(os.path.join(outdir, "snapshots.npz"),
                 **{k: np.stack(v) for k, v in snapshots.items()})
    if getattr(cfg, "plot", False) and hasattr(case, "finalize"):
        case.finalize(sim, history, snapshots, cfg, outdir)
    return sim, history, snapshots
