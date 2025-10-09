from dataclasses import dataclass
import numpy as np


@dataclass
class SNN:
    i0: np.ndarray
    u0: np.ndarray
    V: np.ndarray
    b: np.ndarray
    theta: float
    alpha: float
    beta: float
    T: int
    neurons_n: int
