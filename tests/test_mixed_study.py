"""Regression checks for exact availability totals and balanced site placements."""

import runpy
from itertools import combinations
from math import comb
from pathlib import Path

import pytest

from mixed import MixedScheme

STUDY = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "mixed_study.py"))


@pytest.mark.parametrize("order", ["ES", "SE"])
def test_profile_matches_enumeration_with_a_fixed_subset_of_servers(order):
    scheme = MixedScheme(order)
    # A non-uniform, partial set of available positions, small enough to enumerate.
    ids = tuple(range(8)) + (11, 12, 14, 17)
    for product in (False, True):
        got = STUDY["success_counts"](scheme, order, ids, product)
        for k, count in enumerate(got):
            assert count == sum(
                scheme.can_recover(group, product=product) for group in combinations(ids, k)
            )


@pytest.mark.parametrize(
    "order,secret10,product25,site_products",
    [
        ("ES", 1_116_036_978, 223_089_894_888, (39_069_456, 9_297_612)),
        ("SE", 1_959_234_378, 979_974_320_688, (53_601_372, 45_597_688)),
    ],
)
def test_mixed_study(order, secret10, product25, site_products):
    uniform, sites = STUDY["study"](order, 2027)
    assert len(uniform) == 45 and len(sites) == 72
    assert uniform[10]["secret_ok"] == secret10
    assert uniform[25]["product_ok"] == product25
    for field, first, any_group in (("secret_ok", 4, 21), ("product_ok", 15, 35)):
        assert next(r["available"] for r in uniform if r[field]) == first
        assert next(r["available"] for r in uniform if r[field] == r["total"]) == any_group
    for layout, value in zip(("contiguous", "cyclic"), site_products, strict=True):
        site = next(r for r in sites if r["layout"] == layout and r["extra_missing"] == 8)
        assert site["total"] == 4 * comb(33, 8)
        assert site["secret_ok"] == site["total"]
        assert site["product_ok"] == value
        for lost in (1, 2, 3):
            scenario = next(
                r
                for r in sites
                if r["layout"] == layout and r["sites_down"] == lost and not r["extra_missing"]
            )
            special = order == "ES" and layout == "contiguous"
            assert scenario["total"] == comb(4, lost)
            assert scenario["secret_ok"] == {1: 4, 2: 6, 3: 2 if special else 0}[lost]
            assert scenario["product_ok"] == {1: 4, 2: 2 if special else 0, 3: 0}[lost]
