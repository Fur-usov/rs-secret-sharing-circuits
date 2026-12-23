"""One-factor measurements of the flat and hierarchical Shamir implementations."""

import argparse
import platform
from collections import defaultdict
from functools import partial
from math import comb
from pathlib import Path
from random import Random
from statistics import quantiles

from compare_schemes import sample, write_csv

from concatenation import HierarchicalShamirComposition
from field import PrimeField
from multiplication import (
    is_multiplicative,
    is_strongly_multiplicative,
    multiply_shares,
    reconstruct_product,
)
from shamir import ShamirScheme

# (p, outer n, outer t, inner n, inner t). The control scheme matches p, N, t.
SERIES = {
    "field": [(p, 4, 1, 5, 2) for p in (31, 257, 65537, 2147483647, 4294967291)],
    "blocks": [(257, n, 1, 4, 1) for n in (3, 4, 6, 8, 12, 16, 24, 32)],
    "block_size": [(257, 4, 1, n, 1) for n in (3, 4, 6, 8, 12, 16, 24, 32)],
    "privacy": [(257, 4, 1, 9, t) for t in range(1, 7)],
    "layout": [
        (257, no, to, 36 // no, ti) for to, ti in ((1, 2), (2, 1)) for no in (3, 4, 6, 9, 12)
    ],
}
TITLES = {
    "field": "Размер поля при N = 20, t = 5, уровнях (4,1) и (5,2)",
    "blocks": "Рост числа блоков при четырёх участниках в блоке",
    "block_size": "Рост размера блока при четырёх блоках",
    "privacy": "Приватность при четырёх блоках по девять участников",
    "layout": "Структура групп при N = 36, t = 5, p = 257",
}
OPERATIONS = ("share", "recover_min", "recover_all", "multiply", "product_min")


def access_counts(no, ni, ko, ki):
    """Count subsets by size and number of qualified blocks. Saturate at ko."""
    states = {(0, 0): 1}
    choices = [(j, comb(ni, j)) for j in range(ni + 1)]
    for _ in range(no):
        next_states = defaultdict(int)
        for (size, blocks), count in states.items():
            for j, ways in choices:
                qualified = min(ko, blocks + (j >= ki))
                next_states[size + j, qualified] += count * ways
        states = next_states
    return [states.get((size, ko), 0) for size in range(no * ni + 1)]


def first_size(counts, fraction):
    """Smallest size with success probability at least fraction/100."""
    n = len(counts) - 1
    return next(
        (i for i, count in enumerate(counts) if 100 * count >= fraction * comb(n, i)),
        None,
    )


def parameters(case, scheme):
    base = isinstance(scheme, ShamirScheme)
    if base:
        p = scheme.field.p
        no, to, ni, ti = scheme.n, scheme.t, 1, 0
        strong = is_strongly_multiplicative(scheme)
        mult = is_multiplicative(scheme)
    else:
        p = scheme.outer.field.p
        no, to = scheme.outer.n, scheme.outer.t
        ni, ti = scheme.inner.n, scheme.inner.t
        strong = is_strongly_multiplicative(scheme.outer) and is_strongly_multiplicative(
            scheme.inner
        )
        mult = scheme.is_multiplicative()
    n = no * ni
    bits = (p - 1).bit_length()
    k = (to + 1) * (ti + 1)
    r = n - (no - to) * (ni - ti) + 1
    kp = (2 * to + 1) * (2 * ti + 1) if mult else None
    rp = n - (no - 2 * to) * (ni - 2 * ti) + 1 if mult else None
    if base:
        secret = [comb(n, j) if j >= k else 0 for j in range(n + 1)]
        product = [comb(n, j) if mult and j >= kp else 0 for j in range(n + 1)]
    else:
        secret = access_counts(no, ni, to + 1, ti + 1)
        product = access_counts(no, ni, 2 * to + 1, 2 * ti + 1)
        access = scheme.access_parameters()
        if (access["guaranteed_privacy_size"], access["guaranteed_reconstruction_size"]) != (
            k - 1,
            r,
        ):
            raise ValueError(f"{case}: inconsistent composition parameters")
    for counts, minimum, guaranteed in ((secret, k, r), (product, kp, rp)):
        first = next((i for i, value in enumerate(counts) if value), None)
        if first != minimum or first_size(counts, 100) != guaranteed:
            raise ValueError(f"{case}: access boundaries disagree with counts")
    name = "RS" if base else "RSxRS"
    row = dict(
        case=case,
        scheme=name,
        p=p,
        n=n,
        t=k - 1,
        outer_n=None if base else no,
        outer_t=None if base else to,
        inner_n=None if base else ni,
        inner_t=None if base else ti,
        secret_min=k,
        secret_50=first_size(secret, 50),
        secret_90=first_size(secret, 90),
        secret_any=r,
        product_min=kp,
        product_any=rp,
        multiplicative=mult,
        strongly_multiplicative=strong,
        share_bits=bits,
        distribution_bits=n * bits,
        secret_min_bits=k * bits,
        secret_any_bits=r * bits,
        product_min_bits=kp * bits if mult else None,
        product_any_bits=rp * bits if mult else None,
    )
    counts = [
        dict(
            case=case,
            scheme=name,
            available=j,
            total=comb(n, j),
            secret_ok=secret[j],
            product_ok=product[j],
            secret_probability=secret[j] / comb(n, j),
            product_probability=product[j] / comb(n, j),
        )
        for j in range(n + 1)
    ]
    return row, counts


def operations(scheme, row, seed):
    """Validate the data and prepare exactly the callables measured in one batch."""
    rng = Random(seed)
    left, right = scheme.share(7, rng), scheme.share(11, rng)
    if isinstance(scheme, ShamirScheme):
        multiply = partial(multiply_shares, scheme)
        recover = partial(reconstruct_product, scheme)
        secret_set = left[: scheme.k]
        products = multiply(left, right)
        product_set = products[: 2 * scheme.t + 1]
        survivors = products[scheme.t :]
    else:
        multiply = scheme.multiply_shares
        recover = scheme.reconstruct_product
        to, ti = scheme.outer.t, scheme.inner.t
        secret_set = tuple(s for s in left if s.block <= to and s.participant <= ti)
        products = multiply(left, right)
        product_set = tuple(s for s in products if s.block <= 2 * to and s.participant <= 2 * ti)
        # Complement of a maximal private set: to whole blocks plus ti per other block.
        survivors = tuple(s for s in products if s.block >= to and s.participant >= ti)
        removed = [s.identifier for s in products if s.block < to or s.participant < ti]
        if len(removed) != row["secret_any"] - 1 or not scheme.is_private(removed):
            raise ValueError("Invalid deletion profile")
    if len(secret_set) != row["secret_min"] or scheme.reconstruct(secret_set) != 7:
        raise ValueError("Minimal reconstruction failed")
    if scheme.reconstruct(left) != 7:
        raise ValueError("Full reconstruction failed")
    for remaining, expected in (
        (survivors, row["strongly_multiplicative"]),
        (product_set if row["multiplicative"] else products, row["multiplicative"]),
    ):
        try:
            actual = recover(remaining)
        except ValueError:
            if expected:
                raise
        else:
            if not expected or actual != 77 % row["p"]:
                raise ValueError("Unexpected product or deletion result")
    tasks = {
        "share": partial(scheme.share, 7, rng),
        "recover_min": partial(scheme.reconstruct, secret_set),
        "recover_all": partial(scheme.reconstruct, left),
        "multiply": partial(multiply, left, right),
    }
    if row["multiplicative"]:
        if len(product_set) != row["product_min"]:
            raise ValueError("Unexpected number of product shares")
        tasks["product_min"] = partial(recover, product_set)
    return tasks


def measure(case, config, args, timings, counts):
    p, no, to, ni, ti = config
    field = PrimeField(p)
    schemes = (
        ShamirScheme(field, no * ni, (to + 1) * (ti + 1) - 1),
        HierarchicalShamirComposition(ShamirScheme(field, no, to), ShamirScheme(field, ni, ti)),
    )
    rows = []
    for scheme in schemes:
        row, subsets = parameters(case, scheme)
        rows.append(row)
        counts.extend(subsets)
    durations = defaultdict(list)
    for batch in range(args.rounds + 1):
        inputs = [operations(scheme, row, args.seed + batch) for scheme, row in zip(schemes, rows)]
        for op in OPERATIONS:
            for i in (0, 1) if batch % 2 else (1, 0):
                if op not in inputs[i]:
                    continue
                elapsed = sample(inputs[i][op], args.loops)
                if batch:
                    durations[i, op].append(elapsed)
                    timings.append(
                        dict(
                            case=case,
                            scheme=rows[i]["scheme"],
                            operation=op,
                            batch=batch,
                            us_per_call=elapsed,
                        )
                    )
    for i, row in enumerate(rows):
        for op in OPERATIONS:
            values = durations[i, op]
            stats = quantiles(values, n=4, method="inclusive") if values else [None] * 3
            for label, value in zip(("q1", "median", "q3"), stats):
                row[f"{op}_{label}_us"] = value
    return rows


def summary(rows, counts, args):
    text = [
        "# Сравнение схем Шамира при изменении параметров",
        "",
        f"Python {platform.python_version()}, {platform.system()} {platform.release()}, "
        f"{platform.machine()}. {len(rows) // 2} пар наблюдений. "
        "В пяти сериях 35 различных конфигураций композиции и 19 базовой схемы. Контрольные точки нескольких серий совпадают.",
        "",
        "В каждой паре поле, число участников N и гарантированный размер приватной группы t "
        "одинаковы. Уровни заданы через (число участников, приватность). "
        "Для композиции t = (tₒ + 1)(tᵢ + 1) − 1. В сериях изменения числа участников "
        "использованы p = 257 и tₒ = tᵢ = 1. В серии приватности p = 257, tₒ = 1.",
        "",
        "## Методика",
        "",
        f"Из корня установленного проекта выполните `PYTHONPATH=src python benchmarks/parameter_study.py "
        f"--rounds {args.rounds} --loops {args.loops} --seed {args.seed}`. "
        "Для сохранения нового прогона отдельно задайте --output с другим каталогом.",
        "",
        f"В ячейках времени — медиана {args.rounds} средних по {args.loops} вызовов, мкс. "
        "Часы perf_counter_ns. Один прогревочный пакет до замеров. Порядок двух схем "
        "чередуется между пакетами. В начале каждого пакета готовятся новые раздачи "
        f"чисел 7 и 11 с random.Random({args.seed} + номер пакета). "
        "Проверка простоты модуля, создание схем, подготовка наборов и проверки "
        "корректности выполняются вне замеров. Генерация включает выбор коэффициентов. "
        "Оценки характеризуют последовательную реализацию на Python.",
        "",
        "Выдача и локальное умножение охватывают все N участников. Для восстановления "
        "секрета и произведения берутся первые подходящие блоки и первые подходящие "
        "доли внутри них в минимальном количестве. Отдельно измеряется восстановление "
        "секрета по всем N долям со встроенной проверкой согласованности.",
        "",
        "Доступность рассчитана точно. Для каждого нового блока перебирается число j "
        "представленных участников. Число вариантов предыдущего состояния умножается "
        "на C(nᵢ, j) и добавляется к числу вариантов нового состояния с учётом того, "
        "достаточно ли j для блока. Деление на C(N, m) даёт долю успешных групп "
        "при равномерном выборе m участников без возвращения. Для произведения "
        "пороги блоков и элементов равны 2tₒ + 1 и 2tᵢ + 1.",
        "",
        "k — минимум долей для секрета, m₉₀ — число доступных долей для вероятности "
        "успеха от 90%, r — число долей для любого состава. В колонке «Произведение» "
        "даны минимум и гарантия для вложенного алгоритма. Сильное свойство относится "
        "ко всем приватным группам. Проверяется условие "
        "n ≥ 3t + 1 отдельно для каждого уровня и базовой схемы. В каждом пакете проверен "
        "граничный случай удаления tₒ полных блоков и tᵢ долей из каждого оставшегося "
        "либо t долей у базовой схемы. Прочерк означает недоступность восстановления.",
        "",
        "В parameters.csv приведены параметры и квартильные оценки времени, "
        "в timings.csv — средние по пакетам, в access.csv — целые числа подходящих групп и "
        "вероятности для каждого размера. Полезный объём в битах равен числу переданных "
        "значений, умноженному на ⌈log₂ p⌉. Модель учитывает прямую передачу от раздающего "
        "конечным участникам или от них одному получателю без индексов и заголовков. "
        "Локальное умножение выполняется без обмена.",
    ]
    for series, title in TITLES.items():
        text.extend(
            [
                "",
                f"## {title}",
                "",
                "| Пара | Уровни | p | N | t | k | m₉₀ | r | Произведение | Сильное | Выдача | Восст. k | Восст. N | Умножение | Восст. произв. |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            if not row["case"].startswith(series + "-"):
                continue
            levels = (
                "RS"
                if row["scheme"] == "RS"
                else "({outer_n},{outer_t}) × ({inner_n},{inner_t})".format(**row)
            )
            mult = "{product_min}/{product_any}".format(**row) if row["multiplicative"] else "—"
            strong = "да" if row["strongly_multiplicative"] else "нет"
            values = [row[op + "_median_us"] for op in OPERATIONS]
            durations = " | ".join(f"{value:.2f}" if value is not None else "—" for value in values)
            text.append(
                f"| {row['case']} | {levels} | {row['p']} | {row['n']} | {row['t']} | "
                f"{row['secret_min']} | {row['secret_90']} | {row['secret_any']} | "
                f"{mult} | {strong} | {durations} |"
            )
    text.extend(["", "## Наблюдения", ""])
    by_case = {(row["case"], row["scheme"]): row for row in rows}
    for series, low, high, factor, op in (
        ("field", 1, 5, "При изменении p с 31 до 4 294 967 291", "share"),
        ("blocks", 1, 8, "При росте N с 12 до 128 за счёт числа блоков", "share"),
        ("block_size", 1, 8, "При росте N с 12 до 128 за счёт размера блока", "share"),
        ("privacy", 1, 6, "При росте t с 3 до 13", "recover_min"),
    ):
        metric = "выдача всех долей" if op == "share" else "восстановление по k долям"
        changes = []
        for name in ("RS", "RSxRS"):
            before, after = [
                by_case[f"{series}-{idx}", name][op + "_median_us"] for idx in (low, high)
            ]
            changes.append(f"{name} — от {before:.2f} до {after:.2f} мкс")
        text.append(
            f"- {factor} медианное время операции «{metric}» изменилось у обеих схем. "
            + ", ".join(changes)
            + "."
        )
    layouts = [
        row for row in rows if row["case"].startswith("layout-") and row["scheme"] == "RSxRS"
    ]
    rates = [
        row["secret_probability"]
        for row in counts
        if row["case"].startswith("layout-") and row["scheme"] == "RSxRS" and row["available"] == 12
    ]
    bounds = [row["secret_any"] for row in layouts]
    text.extend(
        [
            f"- При N = 36 и t = 5 минимум равен 6 у обеих схем. Для композиции требование "
            f"по любому составу меняется от {min(bounds)} до {max(bounds)} долей. "
            f"Для 12 случайных участников вероятность восстановления меняется от "
            f"{min(rates):.2%} для (12,1) × (3,2) до {max(rates):.2%} для (3,1) × (12,2). "
            "В первой конфигурации нужны два блока, в каждом из которых присутствуют все три "
            "участника. Во второй достаточно по три участника в двух блоках из трёх по 12 человек. "
            "Для базовой схемы достаточно любых шести.",
            "- При N = 128 и t = 3 перестановка уровней 32 × 4 и 4 × 32 сохраняет r = 36. "
            "Число долей для вероятности успеха от 90% снижается с 18 до 7. В коротких "
            "блоках случайно выбранные участники чаще оказываются по одному в группе, "
            "хотя для восстановления внешней доли необходима пара. При обработке всех "
            "долей число внутренних интерполяций снижается с 32 до 4.",
            "- Стоимость восстановления зависит от способа выбора участников. При "
            "заранее подготовленном минимальном наборе композиция заменяет одну "
            "интерполяцию несколькими меньшими. При передаче всех N долей дополнительно "
            "проверяется согласованность значений, а композиция обрабатывает каждый блок.",
            "- В серии приватности при внутреннем tᵢ = 3 нарушается условие 9 ≥ 3tᵢ + 1, "
            "при tᵢ = 5 нарушается и 9 ≥ 2tᵢ + 1. Базовая схема при N = 36 сохраняет "
            "умножение во всей серии и теряет сильное свойство при переходе от t = 11 к t = 13.",
            "- При переходе от 5 к 32 битам на элемент полезный объём раздачи 20 долей "
            "возрастает со 100 до 640 бит. Пороговые параметры при этом сохраняются.",
        ]
    )
    return "\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--loops", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--output", type=Path, default=Path("results/parameter_study"))
    args = parser.parse_args()
    if args.rounds < 2 or args.loops < 1:
        parser.error("require at least two rounds and one call per round")
    rows, timings, counts = [], [], []
    for series, configs in SERIES.items():
        for index, config in enumerate(configs, 1):
            rows.extend(measure(f"{series}-{index}", config, args, timings, counts))
    report = summary(rows, counts, args)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "parameters.csv", rows)
    write_csv(args.output / "timings.csv", timings)
    write_csv(args.output / "access.csv", counts)
    (args.output / "summary.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
