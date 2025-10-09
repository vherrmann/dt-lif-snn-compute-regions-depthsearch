from itertools import chain, combinations


def geometric_sum(ratio, n):
    if ratio == 1:
        return n + 1
    return (1 - ratio ** (n + 1)) / (1 - ratio)


def all_subsets(iterable):
    items = list(iterable)
    return chain.from_iterable(combinations(items, r) for r in range(len(items) + 1))
