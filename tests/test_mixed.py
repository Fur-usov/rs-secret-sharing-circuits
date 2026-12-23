"""Functional checks for the elliptic example and the two orders of composition."""

from itertools import combinations, product
from random import Random

import pytest

from mixed import EllipticScheme, MixedScheme

# Independent fixture from benchmarks/verify_elliptic.py, in participant order.
POINTS = (
    (2, 2),
    (4, 2),
    (3, 3),
    (5, 3),
    (6, 3),
    (1, 5),
    (2, 5),
    (4, 5),
    (3, 4),
    (5, 4),
    (6, 4),
)
INVALID = (ValueError, TypeError)


def elliptic_access(ids, is_product):
    """Test whether the row for Q lies in the span of the available rows over F7."""

    def row(x, y):
        return (1, x, y, x * x % 7, x * y % 7, y * y % 7)[: 6 if is_product else 3]

    rows = [row(*POINTS[i]) for i in ids]
    target = row(1, 2)
    for col in range(len(target)):
        pivot = next((r for r in rows if r[col]), None)
        if pivot is None:
            continue

        # Eliminating from the target is equivalent to checking the augmented rank.
        def eliminate(r):
            return tuple((a * pivot[col] - b * r[col]) % 7 for a, b in zip(r, pivot))

        rows = [eliminate(r) for r in rows if r != pivot]
        target = eliminate(target)
    return not any(target)


def mixed_access(order, ids, is_product):
    # Shamir requires two distinct points for a secret and three for a product.
    threshold = 3 if is_product else 2
    if order == "ES":
        ready = [i for i in range(11) if sum(j // 4 == i for j in ids) >= threshold]
        return elliptic_access(ready, is_product)
    blocks = [[j % 11 for j in ids if j // 11 == i] for i in range(4)]
    return sum(elliptic_access(block, is_product) for block in blocks) >= threshold


def test_elliptic_example():
    scheme = EllipticScheme()
    assert scheme.n == 11
    left = tuple(enumerate((6, 3, 4, 1, 3, 6, 1, 5, 0, 4, 6)))
    right = tuple(enumerate((6, 1, 2, 4, 5, 4, 5, 0, 4, 6, 0)))
    local = scheme.multiply_shares(left, right[::-1])
    assert sorted(local) == list(enumerate((1, 3, 1, 4, 1, 3, 5, 0, 0, 3, 0)))
    assert scheme.reconstruct(left[:2]) == 4
    assert scheme.reconstruct(right[:2]) == 5
    assert scheme.reconstruct_product(sorted(local)[:5]) == 6


@pytest.mark.parametrize("is_product", [False, True])
def test_elliptic_all_subsets(is_product):
    scheme = EllipticScheme()
    rng = Random(720)
    shares = scheme.share(3, rng)
    if is_product:
        shares = scheme.multiply_shares(shares, scheme.share(4, rng))
    values = dict(shares)
    recover = scheme.reconstruct_product if is_product else scheme.reconstruct
    counts = []
    for m in range(12):
        count = 0
        for ids in combinations(range(11), m):
            expected = elliptic_access(ids, is_product)
            assert scheme.can_recover(iter(ids), product=is_product) == expected
            subset = [(i, values[i]) for i in reversed(ids)]
            if expected:
                count += 1
                assert recover(subset) == (5 if is_product else 3)
            else:
                with pytest.raises(ValueError):
                    recover(subset)
        counts.append(count)
    if is_product:
        assert counts == [0, 0, 0, 0, 0, 36, 426, 330, 165, 55, 11, 1]
    else:
        assert counts == [0, 0, 4, 153, 330, 462, 462, 330, 165, 55, 11, 1]


@pytest.mark.parametrize("order,outer,inner", [("ES", 11, 4), ("SE", 4, 11)])
def test_mixed_all_secret_pairs(order, outer, inner):
    scheme = MixedScheme(order)
    assert (scheme.n, scheme.outer_n, scheme.inner_n) == (44, outer, inner)
    rng = Random(7044)
    for a, b in product(range(7), repeat=2):
        left = scheme.share(a, rng)
        right = scheme.share(b, rng)
        assert [i for i, _ in left] == list(range(44))
        assert all(0 <= v < 7 for _, v in left)
        local = scheme.multiply_shares(left, right[::-1])
        assert sorted(local) == [(i, x * y % 7) for (i, x), (_, y) in zip(left, right)]
        assert scheme.reconstruct(left[::-1]) == a
        assert scheme.reconstruct_product(local) == a * b % 7


@pytest.mark.parametrize("order", ["ES", "SE"])
@pytest.mark.parametrize("is_product", [False, True])
def test_mixed_random_available_sets(order, is_product):
    scheme = MixedScheme(order)
    rng = Random(4321)
    recover = scheme.reconstruct_product if is_product else scheme.reconstruct
    for m in range(45):
        for _ in range(4):
            a, b = rng.randrange(7), rng.randrange(7)
            left, right = dict(scheme.share(a, rng)), dict(scheme.share(b, rng))
            ids = rng.sample(range(44), m)
            available = [(i, left[i]) for i in ids]
            if is_product:
                available = scheme.multiply_shares(available, [(i, right[i]) for i in ids[::-1]])
            expected = mixed_access(order, ids, is_product)
            assert scheme.can_recover(iter(ids), product=is_product) == expected
            if expected:
                assert recover(available) == (a * b % 7 if is_product else a)
            else:
                with pytest.raises(ValueError):
                    recover(available)


@pytest.mark.parametrize("order", ["ES", "SE"])
@pytest.mark.parametrize("is_product", [False, True])
def test_mixed_boundary_groups(order, is_product):
    scheme = MixedScheme(order)
    # First two (respectively five) elliptic points allow reconstruction.
    ne, ns = (5, 3) if is_product else (2, 2)
    # Largest elliptic subsets that cannot yet recover the corresponding value.
    short = {0, 1, 2, 3, 5, 7} if is_product else {0, 3, 7}
    minimum = set()
    incomplete = set()
    for i in range(44):
        e, s = divmod(i, 4) if order == "ES" else (i % 11, i // 11)
        if e < ne and s < ns:
            minimum.add(i)
        if e in short or s < ns - 1:
            incomplete.add(i)
    assert len(minimum) == (15 if is_product else 4)
    assert len(incomplete) == (34 if is_product else 20)
    assert scheme.can_recover(minimum, product=is_product)
    assert all(not scheme.can_recover(minimum - {i}, product=is_product) for i in minimum)
    assert not scheme.can_recover(incomplete, product=is_product)
    for i in set(range(44)) - incomplete:
        assert scheme.can_recover(incomplete | {i}, product=is_product)


@pytest.mark.parametrize("order", ["EE", "SS", ""])
def test_invalid_order(order):
    with pytest.raises(INVALID):
        MixedScheme(order)


@pytest.mark.parametrize("order", ["E", "ES", "SE"])
def test_invalid_addresses_and_shares(order):
    scheme = EllipticScheme() if order == "E" else MixedScheme(order)
    valid = scheme.share(2, Random(19))
    for ids in ((-1,), (scheme.n,), (0, 0), (False,), ("0",)):
        with pytest.raises(INVALID):
            scheme.can_recover(ids)
        bad = [(i, 1) for i in ids]
        with pytest.raises(INVALID):
            scheme.multiply_shares(bad, bad)
    with pytest.raises(INVALID):
        scheme.multiply_shares(valid[:-1], valid[1:])
    with pytest.raises(TypeError):
        scheme.can_recover([0], product="False")
    # Consistent with ShamirScheme, identifiers have bounds, field values reduce modulo 7.
    for value in (-1, 7):
        assert scheme.reconstruct(scheme.share(value, Random(19))) == value % 7
    shifted = [(i, v - 7) for i, v in valid]
    assert scheme.reconstruct(shifted) == 2
    assert scheme.multiply_shares(shifted, valid) == scheme.multiply_shares(valid, valid)
    for value in (False, "3"):
        with pytest.raises(INVALID):
            scheme.share(value)
        bad = ((0, value),) + valid[1:]
        with pytest.raises(INVALID):
            scheme.multiply_shares(valid, bad)
        with pytest.raises(INVALID):
            scheme.reconstruct(bad)
    for recover in (scheme.reconstruct, scheme.reconstruct_product):
        with pytest.raises(INVALID):
            recover(valid + valid[:1])
        with pytest.raises(INVALID):
            recover(valid[:1])
