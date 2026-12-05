import csv, json, os, time
import numpy as np


def _unique_outdir(base):
    outdir = os.path.join(base, time.strftime("%Y%m%d-%H%M%S"))
    suffix = 1
    while os.path.exists(outdir):
        outdir = os.path.join(base, time.strftime("%Y%m%d-%H%M%S") + f"-{suffix}")
        suffix += 1
    os.makedirs(outdir)
    return outdir


def run_case(case, cfg):
    """Build the simulation from a case module, run cfg.steps, record diagnostics
    and snapshots, write outputs. Returns (sim, history, snapshots)."""
    sim = case.build(cfg)
    outdir = _unique_outdir(cfg.outdir)
    snapshot_every = getattr(cfg, "snapshot_every", None)
    history, snapshots = [], {"step": []}
    for step in list(range(0, cfg.steps + 1)):
        if step > 0:
            sim.step()                                # collide -> boundaries -> stream
        if step == 0 or step % cfg.log_every == 0 or step == cfg.steps:
            row = {"step": step, **case.diagnostics(sim)}
            history.append(row)
            print("  ".join(f"{k}={v:.6e}" for k, v in row.items()))
        if hasattr(case, "snapshot") and (step == 0 or step == cfg.steps
                                          or (snapshot_every and step % snapshot_every == 0)):
            snapshots["step"].append(step)
            for name, arr in case.snapshot(sim).items():
                snapshots.setdefault(name, []).append(np.asarray(arr))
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
