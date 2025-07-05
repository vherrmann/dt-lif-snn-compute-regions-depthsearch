import numpy as np
from compute_regions import compute_regions, SNNConfig
import sys

## args
quickp = "--quick" in sys.argv[1:]


# V = np.array(
#     (
#         (0.0, -0.2, -0.1, 0.1),
#         (-0.1, 0.0, -0.1, 0.1),
#         (-0.1, -0.1, 0.0, -0.05),
#         (-0.1, -0.1, 0.05, 0.0),
#     )
# )
# V = np.array(
#     (
#         (0.0, 0.0, 0.0, -0.00),
#         (0.0, 0.0, -0.00, 0.00),
#         (0.0, 0.0, 0.0, 0.01),
#         (0.0, 0.0, 0.01, 0.0),
#     )
# )
# u0 = np.array((0.01, 0.02, 0.04, 0.03))
V = np.array(((0.0, 0.04), (-0.003, 0.0)))
iterations = 20
u0 = np.array((0.1, 0.3))
theta = 1
beta = 0.97
neurons_n = len(u0)
remove_flat_regions = False

T = range(1, iterations + 1, 1)
res = [
    compute_regions(
        SNNConfig(u0, V, theta, beta, t, neurons_n),
        quickp,
        remove_flat_regions,
    )
    for t in T
]
print(res)
print([f"{resn / (((t * t + t + 2) / 2) ** neurons_n):.2f}" for resn, t in zip(res, T)])
