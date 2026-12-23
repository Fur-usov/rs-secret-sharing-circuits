"""Exact availability of two scalar F7 compositions for uniformly sampled replies."""

import argparse
import csv
from collections import Counter
from functools import lru_cache, partial
from itertools import combinations
from math import comb
from pathlib import Path
from random import Random
from time import perf_counter_ns

from mixed import EllipticScheme, MixedScheme

ELLIPTIC = EllipticScheme()
ORDERS = ("ES", "SE")
LAYOUTS = ("contiguous", "cyclic")


def subsets(items):
    for size in range(len(items) + 1):
        yield from combinations(items, size)


@lru_cache(maxsize=None)
def qualifies(layer, indices, product):
    if layer == "S":
        return len(indices) >= (3 if product else 2)
    if layer == "E":
        return ELLIPTIC.can_recover(indices, product=product)
    raise ValueError("unknown layer")


@lru_cache(maxsize=None)
def split_counts(layer, positions, product):
    """Polynomials for a block, conditional on which servers remain eligible."""
    yes = [0] * (len(positions) + 1)
    for chosen in subsets(positions):
        if qualifies(layer, chosen, product):
            yes[len(chosen)] += 1
    no = [comb(len(positions), k) - n for k, n in enumerate(yes)]
    return tuple(no), tuple(yes)


def convolution(left, right):
    result = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        if a:
            for j, b in enumerate(right):
                result[i + j] += a * b
    return result


def success_counts(scheme, order, eligible, product=False):
    """Count all successful m-subsets, for every m, without enumerating 2**44 sets."""
    blocks = [[] for _ in range(scheme.outer_n)]
    for index in sorted(eligible):
        row, col = divmod(index, scheme.inner_n)
        blocks[row].append(col)
    options = [split_counts(order[1], tuple(block), product) for block in blocks]
    # Collapse equal products of polynomials, *after* testing the actual outer set.
    histogram = Counter()
    for active in subsets(range(scheme.outer_n)):
        if qualifies(order[0], active, product):
            factors = tuple(sorted(pair[i in active] for i, pair in enumerate(options)))
            histogram[factors] += 1
    result = [0] * (len(eligible) + 1)
    for factors, multiplicity in histogram.items():
        poly = [multiplicity]
        for factor in factors:
            poly = convolution(poly, factor)
        for m, value in enumerate(poly):
            result[m] += value
    return result


def eligible_servers(layout, unavailable):
    """A fixed assignment of 44 share addresses to four sites of equal size."""
    if layout == "contiguous":
        return tuple(i for i in range(44) if i // 11 not in unavailable)
    if layout == "cyclic":
        return tuple(i for i in range(44) if i % 4 not in unavailable)
    raise ValueError("unknown placement")


def row(order, m, total, secret, product):
    if not (0 <= product <= secret <= total):
        raise AssertionError("invalid counts")
    return dict(
        order=order,
        available=m,
        total=total,
        secret_ok=secret,
        product_ok=product,
        secret_probability=secret / total,
        product_probability=product / total,
    )


def check_run(scheme, available, shares, products, s, t):
    for product, vector, answer in ((False, shares, s), (True, products, (s * t) % 7)):
        subset = [(i, v) for i, v in vector if i in available]
        required = scheme.can_recover(available, product=product)
        recover = scheme.reconstruct_product if product else scheme.reconstruct
        try:
            actual = recover(subset)
        except ValueError:
            if required:
                raise
        else:
            if not required or actual != answer:
                raise AssertionError("access prediction or reconstruction mismatch")


def study(order, seed):
    scheme = MixedScheme(order)
    rng = Random(seed)
    shares = scheme.share(4, rng)
    products = scheme.multiply_shares(shares, scheme.share(5, rng))
    ids = tuple(range(scheme.n))
    main = []
    secret = success_counts(scheme, order, ids)
    product = success_counts(scheme, order, ids, True)
    for m in range(45):
        main.append(row(order, m, comb(44, m), secret[m], product[m]))
        check_run(scheme, set(rng.sample(ids, m)), shares, products, 4, 5)

    sites = []
    for layout in LAYOUTS:
        for missing in (1, 2, 3):
            remaining = 44 - missing * 11
            counts = [[0] * (remaining + 1) for _ in range(2)]
            for lost in combinations(range(4), missing):
                eligible = eligible_servers(layout, lost)
                check_run(scheme, set(eligible), shares, products, 4, 5)
                for flag in (False, True):
                    values = success_counts(scheme, order, eligible, flag)
                    if values[-1] != int(scheme.can_recover(eligible, product=flag)):
                        raise AssertionError("site subset mismatch")
                    for i, value in enumerate(values):
                        counts[flag][i] += value
            # One site plus any number of extra omissions. For 2-3, only whole sites.
            for extra in range(remaining + 1 if missing == 1 else 1):
                m = remaining - extra
                total = comb(4, missing) * comb(remaining, m)
                sites.append(
                    dict(
                        layout=layout,
                        sites_down=missing,
                        extra_missing=extra,
                        **row(order, m, total, counts[0][m], counts[1][m]),
                    )
                )
    return main, sites


def output_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timings(seed):
    """Time local full-set APIs with already cached public recovery coefficients."""
    schemes = {name: MixedScheme(name) for name in ORDERS}
    rows = []
    for batch in range(12):
        data = {}
        for order, scheme in schemes.items():
            rng = Random(seed + batch)
            a, b = scheme.share(4, rng), scheme.share(5, rng)
            products = scheme.multiply_shares(a, b)
            if scheme.reconstruct(a) != 4 or scheme.reconstruct_product(products) != 6:
                raise AssertionError("incorrect full-set recovery")
            data[order] = {
                "share": partial(scheme.share, 4, rng),
                "recover": partial(scheme.reconstruct, a),
                "multiply": partial(scheme.multiply_shares, a, b),
                "recover_product": partial(scheme.reconstruct_product, products),
            }
        for op in data[ORDERS[0]]:
            for order in ORDERS if batch % 2 else ORDERS[::-1]:
                task = data[order][op]
                before = perf_counter_ns()
                for _ in range(12):
                    task()
                elapsed = perf_counter_ns() - before
                if batch:  # Skip warm-up.
                    rows.append(
                        dict(batch=batch, order=order, operation=op, us_per_call=elapsed / 12000)
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mixed_study"))
    parser.add_argument(
        "--seed", type=int, default=2027, help="functional checks and measurement inputs"
    )
    args = parser.parse_args()
    uniform, sites = [], []
    for order in ORDERS:
        first, second = study(order, args.seed)
        uniform.extend(first)
        sites.extend(second)
    args.output.mkdir(parents=True, exist_ok=True)
    output_csv(args.output / "access.csv", uniform)
    output_csv(args.output / "sites.csv", sites)
    output_csv(args.output / "timings.csv", timings(args.seed))
    print(f"{len(uniform)} uniform rows, {len(sites)} site rows in {args.output}")


if __name__ == "__main__":
    main()
