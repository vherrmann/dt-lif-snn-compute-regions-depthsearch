import numpy as np
import math
from helper import all_subsets


def g(snn, t, st):
    i0, u0, V, b, theta, alpha, beta = (
        snn.i0,
        snn.u0,
        snn.V,
        snn.b,
        snn.theta,
        snn.alpha,
        snn.beta,
    )
    return -(
        sum(
            beta ** (t - k)
            * (
                alpha**k * i0
                + b
                + sum(alpha ** (k - l) * V @ st[l - 1] for l in range(1, k + 1))
            )
            for k in range(1, t + 1)
        )
        + beta**t * u0
        - theta * (1 + sum(beta ** (t - k) * st[k] for k in range(1, t)))
    ) / sum(
        beta ** (t - k) * sum(alpha ** (k - l) for l in range(1, k + 1))
        for k in range(1, t + 1)
    )


def get_finite_vertex_bounds(snn):
    lB = ()
    uB = ()
    for i in range(snn.neurons_n):
        sLower = (np.full_like(snn.u0, False),) + tuple(
            np.array([i != j and snn.V[i][j] > 0 for j in range(snn.neurons_n)])
            for t in range(1, snn.T + 1)
        )
        sUpper = (np.full_like(snn.u0, False),) + tuple(
            np.array([i == j or snn.V[i][j] < 0 for j in range(snn.neurons_n)])
            for t in range(1, snn.T + 1)
        )
        lB += (min([g(snn, t, sLower)[i] for t in range(1, snn.T + 1)]),)
        uB += (max([g(snn, t, sUpper)[i] for t in range(1, snn.T + 1)]),)
    return np.array(lB), np.array(uB)


def compute_regions_starting_with(snn, st, lowerBound, upperBound):
    t = len(st)
    if t > snn.T:
        return [(st, lowerBound, upperBound)]
    x = g(snn, t, st)
    swappingNeurons = ((lowerBound < x) & (x < upperBound)).nonzero()[0]
    alwaysActiveNeurons = x <= lowerBound
    regions_n = []
    for nowActive in all_subsets(swappingNeurons):
        inactive = np.setdiff1d(swappingNeurons, nowActive)
        activeNeurons = alwaysActiveNeurons.copy()
        activeNeurons[list(nowActive)] = True

        newSt = st + (activeNeurons,)
        newLowerBound = lowerBound.copy()
        newLowerBound[list(nowActive)] = x[list(nowActive)]
        newUpperBound = upperBound.copy()
        newUpperBound[inactive] = x[inactive]
        regions_n += compute_regions_starting_with(
            snn, newSt, newLowerBound, newUpperBound
        )
    return regions_n


def compute_regions(snn):
    return compute_regions_starting_with(
        snn,
        (np.full_like(snn.u0, False),),
        np.full_like(snn.u0, -math.inf),
        np.full_like(snn.u0, math.inf),
    )
