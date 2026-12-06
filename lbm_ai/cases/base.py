from dataclasses import dataclass


@dataclass
class CaseConfig:
    """Shared run-control fields every case Config inherits."""
    steps: int
    log_every: int
    outdir: str
    plot: bool = False

    def __post_init__(self):
        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError(f"steps must be a positive integer, got {self.steps!r}")
        if not isinstance(self.log_every, int) or self.log_every < 1:
            raise ValueError(f"log_every must be a positive integer, got {self.log_every!r}")
        if not isinstance(self.outdir, str) or not self.outdir:
            raise ValueError(f"outdir must be a non-empty string, got {self.outdir!r}")
