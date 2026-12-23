"""Проверка численного примера из elliptic_codes.tex. Запуск: python3 verify_elliptic.py."""

from collections import Counter
from itertools import combinations, product
from math import comb

P = 7
SECRET = (1, 2)
POINTS = (
    (2, 2), (4, 2), (3, 3), (5, 3), (6, 3), (1, 5),
    (2, 5), (4, 5), (3, 4), (5, 4), (6, 4),
)


def basis(point, dimension):
    x, y = point
    return (1, x, y, x * x % P, x * y % P, y * y % P)[:dimension]


def rank(rows):
    """Ранг над F_7, входные строки сохраняются."""
    pivots = {}
    for row in rows:
        for column, pivot in pivots.items():
            factor = row[column]
            row = tuple((a - factor * b) % P for a, b in zip(row, pivot))
        if any(row):
            column = next(i for i, a in enumerate(row) if a)
            inverse = pow(row[column], -1, P)
            pivots[column] = tuple(a * inverse % P for a in row)
    return len(pivots)


def shares(secret, a, b):
    return tuple((secret + a * (x - 1) + b * (y - 2)) % P for x, y in POINTS)


def check_weights(weights, dimension):
    rows = [basis(point, dimension) for point in POINTS[:len(weights)]]
    result = tuple(sum(w * x for w, x in zip(weights, column)) % P for column in zip(*rows))
    assert result == basis(SECRET, dimension)


def check_access(n, dimension, expected):
    rows = [basis(point, dimension) for point in POINTS[:n]]
    target = basis(SECRET, dimension)
    counts = []
    max_zeros = 0
    for size in range(n + 1):
        suitable = 0
        for group in combinations(range(n), size):
            subset = [rows[i] for i in group]
            current_rank = rank(subset)
            if current_rank < dimension:
                max_zeros = size
            recovers = current_rank == rank(subset + [target])
            suitable += recovers
            if dimension == 3 and n == 11:
                # Сравниваем частоты наблюдений при всех семи значениях секрета.
                frequencies = [
                    Counter(tuple(word[i] for i in group) for word in words)
                    for words in DISTRIBUTIONS
                ]
                private = all(freq == frequencies[0] for freq in frequencies)
                assert private != recovers
        counts.append(suitable)
    assert counts == expected, (counts, expected)
    assert rank(rows) == dimension
    print(f"n={n}, размерность {dimension}, расстояние {n - max_zeros}")
    print("Подходящие группы по числу долей с 0 до", n)
    print("  ".join(f"{size}: {count}/{comb(n, size)}" for size, count in enumerate(counts)))
    return n - max_zeros


DISTRIBUTIONS = [
    [shares(s, a, b) for a, b in product(range(P), repeat=2)] for s in range(P)
]


def main():
    if not __debug__:
        raise RuntimeError("Для проверки нужны включённые assert. Запустите Python без -O.")
    curve = {(x, y) for x, y in product(range(P), repeat=2) if (y*y - x**3 - 3) % P == 0}
    assert curve == set(POINTS) | {SECRET} and len(curve) == 12
    first = shares(4, 2, 3)
    second = shares(5, 1, 2)
    products = tuple(a * b % P for a, b in zip(first, second))
    assert first == (6, 3, 4, 1, 3, 6, 1, 5, 0, 4, 6)
    assert second == (6, 1, 2, 4, 5, 4, 5, 0, 4, 6, 0)
    assert products == (1, 3, 1, 4, 1, 3, 5, 0, 0, 3, 0)
    check_weights((5, 3), 3)
    check_weights((5, 3, 4, 2, 1), 6)
    for dimension, initial, distance in [(3, [0, 0, 4, 153], 8), (6, [0]*5 + [36, 426], 5)]:
        expected = initial + [comb(11, j) for j in range(len(initial), 12)]
        assert check_access(11, dimension, expected) == distance
    check_access(6, 3, [0, 0, 1, 18, 15, 6, 1])
    check_access(6, 6, [0, 0, 0, 0, 0, 1, 1])
    print("Все проверки пройдены.")


if __name__ == "__main__":
    main()
