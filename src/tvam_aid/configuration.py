from dataclasses import dataclass, field
import numpy as np

@dataclass(frozen=True)
class Thresholds:
    """ 
    Lower and upper dose thresholds.

    args:
        lower: lower dose threshold
        upper: upper dose threshold
    """
    lower: float
    upper: float

@dataclass(frozen=True)
class RunConfig:
    """
    Configuration options for a TVAM optimisation run.

    args:
        device: computational device i.e. cpu or gpu
        numIters: number of iterations to complete
        angles: projection angles in degrees
    """
    device: str = 'gpu'
    numIters: int = 1000
    angles: np.ndarray = field(
        default_factory=lambda: np.linspace(0, 360, 360*4, endpoint=False)
    )
