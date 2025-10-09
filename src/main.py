import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors
import compute_regions_cpp
import compute_regions_py
from args import parseCMDLine


def check_res(res):
    sts = [tuple(tuple(s) for s in st) for st, _, _ in res]
    assert len(sts) == len(set(sts)), "Duplicate states found"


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

    lB, uB = compute_regions_py.get_finite_vertex_bounds(snn)
    import matplotlib.patches as patches

    rect = patches.Rectangle(
        lB, uB[0] - lB[0], uB[1] - lB[1], edgecolor="blue", facecolor="none"
    )
    ax.add_patch(rect)
    ax.set_xlim(lB[0] - 0.5, uB[0] + 0.5)
    ax.set_ylim(lB[1] - 0.5, uB[1] + 0.5)
    ax.set_aspect("equal", adjustable="box")
    plt.show()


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
        res = compute_regions_py.compute_regions(snn)

        check_res(res)

        print(f"Regions: {len(res)}")

        if show:
            visualize(snn, res)
