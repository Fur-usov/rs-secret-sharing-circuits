"""Scalar elliptic sharing and two mixed compositions over GF(7).

Identifiers start at zero. Secrets and values are normalized modulo seven.
Recovery assumes honest values and missing shares.
Only public reconstruction coefficients are cached.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from secrets import SystemRandom

from field import PrimeField, require_integer
from linear_algebra import rref
from polynomial import RandomSource, lagrange_weights
from shamir import ShamirScheme, Share

_FIELD = PrimeField(7)
_SHAMIR = ShamirScheme(_FIELD, n=4, t=1)
_Q = (1, 2)
_POINTS = (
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
_Weights = tuple[tuple[int, int], ...]


class _Scheme(ABC):
    field = _FIELD
    n: int

    @abstractmethod
    def share(self, secret: int, rng: RandomSource | None = None) -> tuple[Share, ...]:
        """Return one value per participant."""

    @abstractmethod
    def _weights(self, ids: tuple[int, ...], product: bool) -> _Weights | None:
        """Return public (id, coefficient) pairs for sorted, valid identifiers."""

    def _checked_ids(self, ids: Iterable[int]) -> tuple[int, ...]:
        keys = tuple(ids)
        for i in keys:
            if not 0 <= require_integer(i, "participant") < self.n:
                raise ValueError("participant out of range")
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate participant")
        return keys

    def _values(self, shares: Iterable[Share]) -> dict[int, int]:
        pairs = [(i, self.field.normalize(v)) for i, v in shares]
        self._checked_ids(i for i, _ in pairs)
        return dict(pairs)

    def can_recover(self, ids: Iterable[int], product: bool = False) -> bool:
        if type(product) is not bool:
            raise TypeError("product must be a boolean")
        return self._weights(tuple(sorted(self._checked_ids(ids))), product) is not None

    def multiply_shares(self, left: Iterable[Share], right: Iterable[Share]) -> tuple[Share, ...]:
        """Pair by address; even one participant can form a local product."""
        a, b = self._values(left), self._values(right)
        if a.keys() != b.keys():
            raise ValueError("both inputs must refer to the same participants")
        return tuple((i, self.field.mul(v, b[i])) for i, v in a.items())

    def _recover(self, shares: Iterable[Share], product: bool) -> int:
        values = self._values(shares)
        weights = self._weights(tuple(sorted(values)), product)
        if weights is None:
            raise ValueError("this set of participants cannot reconstruct the requested value")
        return sum(w * values[i] for i, w in weights) % self.field.p

    def reconstruct(self, shares: Iterable[Share]) -> int:
        return self._recover(shares, product=False)

    def reconstruct_product(self, shares: Iterable[Share]) -> int:
        return self._recover(shares, product=True)


class EllipticScheme(_Scheme):
    """Evaluate L(3[O]) on y² = x³ + 3, using Q = (1, 2) for the secret."""

    n = len(_POINTS)
    points = _POINTS

    def share(self, secret: int, rng: RandomSource | None = None) -> tuple[Share, ...]:
        s = self.field.normalize(secret)
        rng = rng if rng is not None else SystemRandom()
        p = self.field.p
        a, b = rng.randrange(p), rng.randrange(p)
        return tuple(
            (i, (s + a * (x - _Q[0]) + b * (y - _Q[1])) % p) for i, (x, y) in enumerate(self.points)
        )

    @staticmethod
    @cache
    def _weights(ids: tuple[int, ...], product: bool) -> _Weights | None:
        # Solve M^T w = b(Q)^T in the basis of L(3[O]) or L(6[O]).
        def basis(point: tuple[int, int]) -> tuple[int, ...]:
            x, y = point
            return (1, x, y, x * x, x * y, y * y) if product else (1, x, y)

        columns = [basis(_POINTS[i]) for i in ids] + [basis(_Q)]
        rows, pivots = rref(_FIELD, list(zip(*columns)))
        if len(ids) in pivots:  # Pivot in the augmented column.
            return None
        # Free variables may be set to zero.
        return tuple((ids[j], row[-1]) for j, row in zip(pivots, rows) if row[-1])


class _ShamirLevel(_Scheme):
    """Translate between zero-based IDs and Shamir's nonzero evaluation points."""

    n = _SHAMIR.n

    def share(self, secret: int, rng: RandomSource | None = None) -> tuple[Share, ...]:
        return tuple((i, v) for i, (_, v) in enumerate(_SHAMIR.share(secret, rng)))

    @staticmethod
    @cache
    def _weights(ids: tuple[int, ...], product: bool) -> _Weights | None:
        threshold = (2 if product else 1) * _SHAMIR.t + 1
        if len(ids) < threshold:
            return None
        points = [_SHAMIR.points[i] for i in ids]
        return tuple(zip(ids, lagrange_weights(_FIELD, points)))


@dataclass(frozen=True)
class MixedScheme(_Scheme):
    """ES uses 11 groups of 4. SE uses 4 groups of 11. Outer level first."""

    order: str
    n = EllipticScheme.n * _ShamirLevel.n

    def __post_init__(self) -> None:
        if self.order not in ("ES", "SE"):
            raise ValueError("order must be 'ES' or 'SE'")

    @property
    def outer(self) -> _Scheme:
        return EllipticScheme() if self.order == "ES" else _ShamirLevel()

    @property
    def inner(self) -> _Scheme:
        return _ShamirLevel() if self.order == "ES" else EllipticScheme()

    @property
    def outer_n(self) -> int:
        return self.outer.n

    @property
    def inner_n(self) -> int:
        return self.inner.n

    def share(self, secret: int, rng: RandomSource | None = None) -> tuple[Share, ...]:
        rng = rng if rng is not None else SystemRandom()
        inner = self.inner
        return tuple(
            (row * inner.n + col, value)
            for row, intermediate in self.outer.share(secret, rng)
            for col, value in inner.share(intermediate, rng)
        )

    def _weights(self, ids: tuple[int, ...], product: bool) -> _Weights | None:
        outer, inner = self.outer, self.inner
        blocks: list[list[int]] = [[] for _ in range(outer.n)]
        for i in ids:
            row, col = divmod(i, inner.n)
            blocks[row].append(col)

        qualified = {}
        for row, columns in enumerate(blocks):
            weights = inner._weights(tuple(columns), product)
            if weights is not None:
                qualified[row] = weights
        outer_weights = outer._weights(tuple(qualified), product)
        if outer_weights is None:
            return None
        # Combine the two linear maps so no intermediate shares need storing.
        return tuple(
            (row * inner.n + col, a * b % self.field.p)
            for row, a in outer_weights
            for col, b in qualified[row]
        )
