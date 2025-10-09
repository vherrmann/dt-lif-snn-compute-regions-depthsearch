import argparse
from datatypes import SNN
import numpy as np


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
        default=default_use_cpp,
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
