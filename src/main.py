import numpy as np
import math
from itertools import chain, combinations
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors
from dataclasses import dataclass
import argparse
import compute_regions_cpp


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


def geometric_sum(ratio, n):
    if ratio == 1:
        return n + 1
    return (1 - ratio ** (n + 1)) / (1 - ratio)


def all_subsets(iterable):
    items = list(iterable)
    return chain.from_iterable(combinations(items, r) for r in range(len(items) + 1))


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


def check_res(res):
    sts = [tuple(tuple(s) for s in st) for st, _, _ in res]
    assert len(sts) == len(set(sts)), "Duplicate states found"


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


def visualize(snn, res):
    def repl_inf(it):
        return tuple(
            (-1e10 if np.isneginf(x) else (1e10 if np.isposinf(x) else x)) for x in it
        )

    def uint2colScal(x):
        n = 4
        return (1 / n) * math.log(1 + (math.exp(n) - 1) * x / math.pow(2, snn.T))

    fig, ax = plt.subplots()

    for st, lowerBound, upperBound in res:
        lowerBound = repl_inf(lowerBound)
        upperBound = repl_inf(upperBound)
        width = upperBound[0] - lowerBound[0]
        height = upperBound[1] - lowerBound[1]
        if width < 0.0001 or height < 0.0001:
            print("highlighting small region", st, lowerBound, upperBound)
            ax.add_patch(
                Rectangle(
                    lowerBound,
                    max(width, 0.01),
                    max(height, 0.01),
                    alpha=0.8,
                    facecolor="white",
                    zorder=10,
                )
            )
        else:
            num_st = map(
                lambda sti: sti.dot(1 << np.arange(sti.size)[::-1]),
                np.array(st).transpose(),
            )
            hex_color = mcolors.to_hex(tuple(uint2colScal(x) for x in num_st) + (0,))
            ax.add_patch(
                Rectangle(
                    lowerBound,
                    width,
                    height,
                    alpha=0.7,
                    facecolor=hex_color,
                    edgecolor="black",
                    zorder=1,
                )
            )

    lB, uB = get_finite_vertex_bounds(snn)
    import matplotlib.patches as patches

    rect = patches.Rectangle(
        lB, uB[0] - lB[0], uB[1] - lB[1], edgecolor="blue", facecolor="none"
    )
    ax.add_patch(rect)
    ax.set_xlim(lB[0] - 0.5, uB[0] + 0.5)
    ax.set_ylim(lB[1] - 0.5, uB[1] + 0.5)
    ax.set_aspect("equal", adjustable="box")
    plt.show()


def parse_array(arg):
    """Convert a comma-separated string into a numpy array or 2D array."""
    if ";" in arg:  # 2D array
        rows = arg.split(";")
        return np.array([list(map(float, row.split(","))) for row in rows])
    else:  # 1D array
        return np.array(list(map(float, arg.split(","))))


def parseCMDLine():
    # Default values
    default_V = np.array([[0.0, 0.0], [0.0, 0.0]])
    default_T = 10
    default_i0 = np.array([0.0, 0.0])
    default_u0 = np.array([0.0, 0.0])
    default_b = np.array([0.0, 0.0])
    default_theta = 1.0
    default_alpha = 0.0
    default_beta = 1.0
    default_show = False
    default_use_cpp = False

    # Argument parser
    parser = argparse.ArgumentParser(
        description="Read neural network parameters from command line."
    )
    parser.add_argument(
        "-V",
        type=parse_array,
        default=default_V,
        help="matrix, rows separated by ';', elements by ','",
    )
    parser.add_argument("-T", type=int, default=default_T, help="Simulation steps")
    parser.add_argument(
        "-i0",
        type=parse_array,
        default=default_i0,
        help="Initial input, elements separated by ','",
    )
    parser.add_argument(
        "-u0",
        type=parse_array,
        default=default_u0,
        help="Initial membrane potential, elements separated by ','",
    )
    parser.add_argument(
        "-b",
        type=parse_array,
        default=default_b,
        help="Bias vector, elements separated by ','",
    )
    parser.add_argument(
        "-theta", type=float, default=default_theta, help="Threshold value"
    )
    parser.add_argument(
        "-alpha", type=float, default=default_alpha, help="Input decay rate"
    )
    parser.add_argument(
        "-beta", type=float, default=default_beta, help="Membrane potential decay rate"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=default_show,
        help="Show visualization of regions",
    )
    parser.add_argument(
        "--use-cpp",
        action="store_true",
        default=default_show,
        help="Use quick C++ implementation",
    )

    args = parser.parse_args()

    neurons_n = len(args.u0)

    assert (
        args.i0.shape[0] == neurons_n
    ), f"i0 length {args.i0.shape[0]} does not match neurons_n {neurons_n}"
    assert (
        args.b.shape[0] == neurons_n
    ), f"b length {args.b.shape[0]} does not match neurons_n {neurons_n}"
    assert args.V.shape == (
        neurons_n,
        neurons_n,
    ), f"V shape {args.V.shape} does not match (neurons_n, neurons_n) = ({neurons_n},{neurons_n})"
    assert (
        (neurons_n == 2) if args.show else True
    ), "Visualization only supported for 2 neurons"
    assert (
        args.show and args.use_cpp
    ) == False, "C++ implementation does not support visualization"

    snn = SNN(
        i0=args.i0,
        u0=args.u0,
        V=args.V,
        b=args.b,
        theta=args.theta,
        alpha=args.alpha,
        beta=args.beta,
        T=args.T,
        neurons_n=neurons_n,
    )
    return snn, args.show, args.use_cpp


if __name__ == "__main__":
    snn, show, use_cpp = parseCMDLine()
    if use_cpp:
        snnConfig = compute_regions_cpp.SNNConfig(
            snn.i0,
            snn.u0,
            snn.V,
            snn.b,
            snn.theta,
            snn.alpha,
            snn.beta,
            snn.T,
            snn.neurons_n,
        )
        n = compute_regions_cpp.compute_regions(snnConfig)
        print(f"Regions: {n}")
    else:
        res = compute_regions(snn)

        check_res(res)

        print(f"Regions: {len(res)}")

        if show:
            visualize(snn, res)
