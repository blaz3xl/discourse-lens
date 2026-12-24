"""Corpus-linguistic statistics in plain Python, with explicit formulas.

Every function is pure and deterministic: it receives counts and returns numbers,
never text. The formulas follow the published definitions named in each docstring
so a reviewer can check a figure by hand, and the tests reproduce worked examples
from those publications. Nothing here interprets a result.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from functools import lru_cache
from itertools import combinations
from typing import Any

LN2 = math.log(2.0)


# --------------------------------------------------------------------------- #
# Distribution functions
# --------------------------------------------------------------------------- #


def _gamma_q(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) (series / continued fraction)."""
    if x < 0 or a <= 0:
        raise ValueError("gamma arguments are out of range")
    if x == 0:
        return 1.0
    log_prefactor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        n = a
        for _ in range(10_000):
            n += 1
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(log_prefactor))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return min(1.0, math.exp(log_prefactor) * h)


def chi2_sf(value: float, df: int) -> float:
    """Upper-tail probability of the chi-square distribution."""
    if df < 1:
        raise ValueError("degrees of freedom must be positive")
    if value <= 0:
        return 1.0
    return _gamma_q(df / 2.0, value / 2.0)


def normal_sf(z: float) -> float:
    """Upper-tail probability of the standard normal distribution."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# --------------------------------------------------------------------------- #
# Frequencies
# --------------------------------------------------------------------------- #


def per_million(count: int, total: int) -> float:
    return count * 1_000_000 / total if total else 0.0


def wilson_interval(count: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson (1927) score interval for a proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = count / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (max(0.0, (centre - margin) / denominator), min(1.0, (centre + margin) / denominator))


# --------------------------------------------------------------------------- #
# Keyness (Rayson & Garside 2000; Hardie 2014; Gabrielatos 2018; Monroe et al. 2008)
# --------------------------------------------------------------------------- #


def log_likelihood(a: int, b: int, c: int, d: int) -> float:
    """Signed-free G2 for frequencies a, b in corpora of c and d tokens.

    Two-term formula of Rayson & Garside (2000), as used by Wmatrix and AntConc.
    """
    if c <= 0 or d <= 0:
        return 0.0
    e1 = c * (a + b) / (c + d)
    e2 = d * (a + b) / (c + d)
    total = 0.0
    if a:
        total += a * math.log(a / e1)
    if b:
        total += b * math.log(b / e2)
    return max(0.0, 2.0 * total)


def bic_ll(ll: float, total_tokens: int) -> float:
    """Approximate Bayes factor of a G2 value (Wilson 2013), one degree of freedom."""
    return ll - math.log(total_tokens) if total_tokens > 0 else 0.0


def log_ratio(a: int, b: int, c: int, d: int) -> float:
    """Hardie's Log Ratio: binary log of the ratio of relative frequencies.

    A zero frequency is replaced by 0.5, following Hardie (2014).
    """
    if c <= 0 or d <= 0:
        return 0.0
    left = (a or 0.5) / c
    right = (b or 0.5) / d
    return math.log2(left / right)


def log_ratio_interval(
    a: int, b: int, c: int, d: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Wald interval of the Log Ratio (log relative risk, base 2)."""
    if c <= 0 or d <= 0:
        return (0.0, 0.0)
    x, y = a or 0.5, b or 0.5
    centre = math.log((x / c) / (y / d))
    error = math.sqrt(max(0.0, 1 / x - 1 / c + 1 / y - 1 / d))
    return ((centre - z * error) / LN2, (centre + z * error) / LN2)


def percent_diff(a: int, b: int, c: int, d: int) -> float | None:
    """%DIFF (Gabrielatos & Marchi 2011); undefined when the reference count is zero."""
    if b == 0 or c <= 0 or d <= 0:
        return None
    left, right = a / c, b / d
    return (left - right) * 100 / right


def log_odds_dirichlet(
    left: Mapping[str, int], right: Mapping[str, int], *, prior_scale: float = 0.01
) -> dict[str, tuple[float, float]]:
    """Weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008).

    The prior is the pooled frequency distribution scaled by ``prior_scale``. Returns
    ``{word: (delta, z)}``; positive values are over-represented on the left.
    """
    n_left, n_right = sum(left.values()), sum(right.values())
    pooled = Counter(left)
    pooled.update(right)
    prior = {word: count * prior_scale for word, count in pooled.items()}
    prior_total = sum(prior.values())
    result: dict[str, tuple[float, float]] = {}
    for word, alpha in prior.items():
        y_left, y_right = left.get(word, 0) + alpha, right.get(word, 0) + alpha
        rest_left = n_left + prior_total - y_left
        rest_right = n_right + prior_total - y_right
        if rest_left <= 0 or rest_right <= 0:
            continue
        delta = math.log(y_left / rest_left) - math.log(y_right / rest_right)
        z = delta / math.sqrt(1 / y_left + 1 / y_right)
        result[word] = (delta, z)
    return result


# --------------------------------------------------------------------------- #
# Association of word pairs (Evert 2008; Rychly 2008; Gries 2013)
# --------------------------------------------------------------------------- #


def association_measures(o11: int, r1: int, c1: int, n: int, span: int = 1) -> dict[str, float]:
    """Association scores of a node/collocate pair.

    o11: co-occurrences; r1: node frequency; c1: collocate frequency; n: corpus size;
    span: window size in tokens (left + right), used for the expected frequency.
    """
    if min(o11, r1, c1, n) < 0 or n == 0 or r1 == 0 or c1 == 0:
        return {}
    window = r1 * span
    expected = window * c1 / n
    result: dict[str, float] = {"expected": expected}
    if o11 > 0 and expected > 0:
        result["mi"] = math.log2(o11 / expected)
        result["mi3"] = math.log2(o11**3 / expected)
        result["t_score"] = (o11 - expected) / math.sqrt(o11)
        result["log_dice"] = 14 + math.log2(2 * o11 / (r1 + c1))
    o12 = max(0, window - o11)
    o21 = max(0, c1 - o11)
    o22 = max(0, n - window - c1 + o11)
    result["log_likelihood"] = g2_table(((o11, o12), (o21, o22)))
    if o11 + o12 and o21 + o22:
        # P(collocate | node window) - P(collocate | elsewhere)
        result["delta_p"] = o11 / (o11 + o12) - o21 / (o21 + o22)
    return result


# --------------------------------------------------------------------------- #
# Dispersion (Juilland et al. 1970; Gries 2008; Lijffijt & Gries 2012; Burch et al. 2017)
# --------------------------------------------------------------------------- #


def juilland_d(frequencies: Sequence[float]) -> float | None:
    """Juilland's D over (normalised) frequencies in n >= 2 parts."""
    n = len(frequencies)
    if n < 2:
        return None
    mean = sum(frequencies) / n
    if mean == 0:
        return None
    sd = math.sqrt(sum((value - mean) ** 2 for value in frequencies) / n)
    return 1 - (sd / mean) / math.sqrt(n - 1)


def deviation_of_proportions(
    counts: Sequence[int], sizes: Sequence[int]
) -> tuple[float, float] | None:
    """Gries' DP and its normalised version (Lijffijt & Gries 2012).

    0 means a perfectly even distribution, values near 1 an extremely clumped one.
    """
    total, size = sum(counts), sum(sizes)
    if len(counts) != len(sizes) or len(sizes) < 2 or not total or not size:
        return None
    expected = [value / size for value in sizes]
    observed = [value / total for value in counts]
    dp = 0.5 * sum(abs(e - o) for e, o in zip(expected, observed, strict=True))
    smallest = min(value for value in expected if value > 0)
    normalised = dp / (1 - smallest) if smallest < 1 else 0.0
    return dp, normalised


def range_count(counts: Sequence[int]) -> int:
    return sum(1 for value in counts if value)


def average_reduced_frequency(positions: Sequence[int], corpus_size: int) -> float:
    """Average reduced frequency (Savicky & Hlavacova 2002), corpus read as a circle."""
    f = len(positions)
    if not f or not corpus_size:
        return 0.0
    ordered = sorted(positions)
    v = corpus_size / f
    distances = [ordered[i] - ordered[i - 1] for i in range(1, f)]
    distances.append(ordered[0] + corpus_size - ordered[-1])
    return sum(min(distance, v) for distance in distances) / v


# --------------------------------------------------------------------------- #
# Lexical diversity (Covington & McFall 2010; McCarthy & Jarvis 2007, 2010)
# --------------------------------------------------------------------------- #


def mattr(tokens: Sequence[str], window: int = 50) -> float | None:
    """Moving-average type-token ratio."""
    if window < 1 or not tokens:
        return None
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts = Counter(tokens[:window])
    total = len(counts) / window
    steps = 1
    for index in range(window, len(tokens)):
        old = tokens[index - window]
        counts[old] -= 1
        if not counts[old]:
            del counts[old]
        counts[tokens[index]] += 1
        total += len(counts) / window
        steps += 1
    return total / steps


def _mtld_pass(tokens: Sequence[str], threshold: float) -> float:
    factors, types, count = 0.0, set(), 0
    ttr = 1.0
    for token in tokens:
        count += 1
        types.add(token)
        ttr = len(types) / count
        if ttr <= threshold:
            factors += 1
            types, count, ttr = set(), 0, 1.0
    if count:
        factors += (1 - ttr) / (1 - threshold)
    return len(tokens) / factors if factors else float(len(tokens))


def mtld(tokens: Sequence[str], threshold: float = 0.72) -> float | None:
    """Measure of textual lexical diversity, mean of forward and backward passes."""
    if not tokens:
        return None
    return (_mtld_pass(tokens, threshold) + _mtld_pass(tokens[::-1], threshold)) / 2


def hdd(tokens: Sequence[str], sample: int = 42) -> float | None:
    """HD-D: expected type-token ratio of a random 42-token sample (hypergeometric)."""
    n = len(tokens)
    if n < sample:
        return None
    total = 0.0
    log_all = _log_choose(n, sample)
    for frequency in Counter(tokens).values():
        absent = (
            math.exp(_log_choose(n - frequency, sample) - log_all) if n - frequency >= sample else 0.0
        )
        total += (1 - absent) / sample
    return total


def guiraud(types: int, tokens: int) -> float:
    return types / math.sqrt(tokens) if tokens else 0.0


def shannon_entropy(counts: Iterable[int]) -> float:
    values = [value for value in counts if value > 0]
    total = sum(values)
    return -sum(v / total * math.log2(v / total) for v in values) if total else 0.0


# --------------------------------------------------------------------------- #
# Contingency tables
# --------------------------------------------------------------------------- #


def _log_choose(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _margins(table: Sequence[Sequence[float]]) -> tuple[list[float], list[float], float]:
    rows = [float(sum(row)) for row in table]
    columns = [float(sum(row[j] for row in table)) for j in range(len(table[0]))]
    return rows, columns, float(sum(rows))


def g2_table(table: Sequence[Sequence[float]]) -> float:
    rows, columns, total = _margins(table)
    if not total:
        return 0.0
    value = 0.0
    for i, row in enumerate(table):
        for j, observed in enumerate(row):
            expected = rows[i] * columns[j] / total
            if observed > 0 and expected > 0:
                value += observed * math.log(observed / expected)
    return max(0.0, 2 * value)


def chi_square(table: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Pearson chi-square with Cramer's V, expected counts and adjusted residuals.

    ``valid`` applies Cochran's rule: no expected count under 1 and at most 20% under 5.
    """
    if not table or not table[0] or any(len(row) != len(table[0]) for row in table):
        raise ValueError("a contingency table must be rectangular")
    keep_rows = [i for i, row in enumerate(table) if sum(row)]
    keep_columns = [j for j in range(len(table[0])) if sum(row[j] for row in table)]
    reduced = [[table[i][j] for j in keep_columns] for i in keep_rows]
    if len(keep_rows) < 2 or len(keep_columns) < 2:
        return {"statistic": 0.0, "df": 0, "p": 1.0, "cramers_v": 0.0, "n": sum(map(sum, table)),
                "expected": [], "residuals": [], "valid": False}
    rows, columns, total = _margins(reduced)
    statistic, small, minimum = 0.0, 0, math.inf
    expected_table, residual_table = [], []
    for i, row in enumerate(reduced):
        expected_row, residual_row = [], []
        for j, observed in enumerate(row):
            expected = rows[i] * columns[j] / total
            statistic += (observed - expected) ** 2 / expected
            small += expected < 5
            minimum = min(minimum, expected)
            variance = expected * (1 - rows[i] / total) * (1 - columns[j] / total)
            residual_row.append((observed - expected) / math.sqrt(variance) if variance > 0 else 0.0)
            expected_row.append(expected)
        expected_table.append(expected_row)
        residual_table.append(residual_row)
    df = (len(rows) - 1) * (len(columns) - 1)
    k = min(len(rows), len(columns)) - 1
    return {
        "statistic": statistic, "df": df, "p": chi2_sf(statistic, df),
        "cramers_v": math.sqrt(statistic / (total * k)), "n": int(total),
        "expected": expected_table, "residuals": residual_table,
        "valid": minimum >= 1 and small <= 0.2 * len(rows) * len(columns),
        "kept_rows": keep_rows, "kept_columns": keep_columns,
    }


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test for a 2x2 table (sum of tables as or less likely)."""
    if min(a, b, c, d) < 0:
        raise ValueError("counts cannot be negative")
    row, column, total = a + b, a + c, a + b + c + d
    if not total:
        return 1.0
    log_all = _log_choose(total, column)

    def log_p(x: int) -> float:
        return _log_choose(row, x) + _log_choose(total - row, column - x) - log_all

    # Probabilities rise to one mode and fall after it, so each tail is added from its edge
    # outwards until the terms stop counting: large samples need thousands of terms, not millions.
    low, high = max(0, column - (total - row)), min(row, column)
    mode = min(high, max(low, (row + 1) * (column + 1) // (total + 2)))
    threshold = log_p(a) + 1e-7
    if log_p(mode) <= threshold:
        return 1.0

    def tail(x: int, step: int) -> float:
        added = 0.0
        while low <= x <= high:
            term = math.exp(log_p(x))
            added += term
            if term <= added * 1e-16:
                break
            x += step
        return added

    def edge(step: int) -> int:
        """Nearest table to the mode, in one direction, that is as unlikely as the observed one."""
        near, far = 0, (high - mode if step > 0 else mode - low) + 1
        while far - near > 1:
            middle = (near + far) // 2
            near, far = (near, middle) if log_p(mode + step * middle) <= threshold else (middle, far)
        return mode + step * far

    return min(1.0, tail(edge(-1), -1) + tail(edge(1), 1))


def odds_ratio(a: int, b: int, c: int, d: int, z: float = 1.959963984540054) -> dict[str, float]:
    """Odds ratio with Wald interval; Haldane-Anscombe correction when a cell is empty."""
    if 0 in (a, b, c, d):
        x, y, u, v = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        x, y, u, v = float(a), float(b), float(c), float(d)
    log_value = math.log(x * v / (y * u))
    error = math.sqrt(1 / x + 1 / y + 1 / u + 1 / v)
    return {"odds_ratio": math.exp(log_value), "low": math.exp(log_value - z * error),
            "high": math.exp(log_value + z * error)}


# --------------------------------------------------------------------------- #
# Group comparison without distributional assumptions
# --------------------------------------------------------------------------- #


def mann_whitney(left: Sequence[float], right: Sequence[float]) -> dict[str, float]:
    """Mann-Whitney U with Cliff's delta as effect size.

    The p value counts every way of splitting the values in small groups, ties included, and uses the
    normal approximation with tie correction in larger ones.
    """
    n1, n2 = len(left), len(right)
    if not n1 or not n2:
        raise ValueError("both samples need at least one value")
    pooled = sorted([(value, 0) for value in left] + [(value, 1) for value in right])
    ranks_left, ties, index = 0.0, [], 0
    while index < len(pooled):
        end = index
        while end + 1 < len(pooled) and pooled[end + 1][0] == pooled[index][0]:
            end += 1
        ties.append(end - index + 1)
        ranks_left += ((index + end) / 2 + 1) * sum(1 for item in pooled[index : end + 1] if item[1] == 0)
        index = end + 1
    u = ranks_left - n1 * (n1 + 1) / 2
    n = n1 + n2
    if n1 * n2 <= _EXACT_PAIRS:
        p = _rank_sum_tails(min(n1, n2), tuple(ties))[round(abs(2 * u - n1 * n2))] / math.comb(n, n1)
    else:
        variance = n1 * n2 / 12 * ((n + 1) - sum(size**3 - size for size in ties) / (n * (n - 1)))
        z = 0.0 if variance <= 0 else (abs(u - n1 * n2 / 2) - 0.5) / math.sqrt(variance)
        p = min(1.0, 2 * normal_sf(max(0.0, z)))
    return {"u": u, "p": p, "cliffs_delta": 2 * u / (n1 * n2) - 1}


_EXACT_PAIRS = 400  # twenty texts against twenty


@lru_cache(maxsize=512)
def _rank_sum_tails(n1: int, ties: tuple[int, ...]) -> list[int]:
    """In how many draws of n1 values the doubled rank sum lies at least d away from the middle, for each d.

    ``ties`` holds how many values share each rank, in order. The number of draws for every sum is one
    coefficient of a polynomial kept in a single integer, with room for ``width`` bits each.
    """
    n = sum(ties)
    width = math.comb(n, n1).bit_length()
    draws, seen = [1] + [0] * n1, 0
    for size in ties:
        rank = 2 * seen + size + 1
        for _ in range(size):
            for taken in range(min(n1, seen + 1), max(0, n1 - n + seen), -1):
                draws[taken] += draws[taken - 1] << rank * width
            seen += 1
    middle, mask = n1 * (n + 1), (1 << width) - 1
    tails, total = [0] * (n1 * (n - n1) + 1), 0
    for distance in range(len(tails) - 1, -1, -1):
        total += sum(draws[n1] >> at * width & mask for at in {middle - distance, middle + distance})
        tails[distance] = total
    return tails


def least_p(n1: int, n2: int) -> float:
    """The smallest two-sided p that groups of these sizes can give: every value of one above the other."""
    return min(1.0, 2 / math.comb(n1 + n2, n1))


def permutation_test(
    left: Sequence[float], right: Sequence[float], *, iterations: int = 5_000, seed: int = 20_08
) -> float:
    """Two-sided permutation p value for a difference of means, texts as units."""
    if not left or not right:
        raise ValueError("both samples need at least one value")
    pooled = [*left, *right]
    n1 = len(left)
    observed = abs(sum(left) / n1 - sum(right) / len(right))
    if math.comb(len(pooled), n1) <= iterations:
        total, hits = 0, 0
        whole = sum(pooled)
        for chosen in combinations(range(len(pooled)), n1):
            part = sum(pooled[i] for i in chosen)
            total += 1
            hits += abs(part / n1 - (whole - part) / len(right)) >= observed - 1e-12
        return hits / total
    rng = random.Random(seed)
    hits = 0
    for _ in range(iterations):
        rng.shuffle(pooled)
        hits += abs(sum(pooled[:n1]) / n1 - sum(pooled[n1:]) / len(right)) >= observed - 1e-12
    return (hits + 1) / (iterations + 1)


def bootstrap_interval(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] | None = None,
    *,
    iterations: int = 2_000,
    level: float = 0.95,
    seed: int = 20_08,
) -> tuple[float, float] | None:
    """Percentile bootstrap interval, resampling the given units (normally texts)."""
    if len(values) < 2:
        return None
    compute = statistic or (lambda sample: sum(sample) / len(sample))
    rng = random.Random(seed)
    size = len(values)
    results = sorted(compute([values[rng.randrange(size)] for _ in range(size)]) for _ in range(iterations))
    tail = (1 - level) / 2
    return (results[int(tail * iterations)], results[min(iterations - 1, int((1 - tail) * iterations))])


# --------------------------------------------------------------------------- #
# Multiple testing
# --------------------------------------------------------------------------- #


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm (1979) step-down adjusted p values."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini & Hochberg (1995) false-discovery-rate adjusted p values."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i], reverse=True)
    adjusted, running = [0.0] * m, 1.0
    for position, index in enumerate(order):
        rank = m - position
        running = min(running, p_values[index] * m / rank)
        adjusted[index] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------- #
# Agreement between coders (Cohen 1960; Krippendorff 2011; Gwet 2008)
# --------------------------------------------------------------------------- #


def percent_agreement(first: Sequence[Hashable], second: Sequence[Hashable]) -> float:
    if len(first) != len(second) or not first:
        raise ValueError("agreement needs two codings of the same units")
    return sum(a == b for a, b in zip(first, second, strict=True)) / len(first)


def cohen_kappa(first: Sequence[Hashable], second: Sequence[Hashable]) -> float | None:
    observed = percent_agreement(first, second)
    n = len(first)
    left, right = Counter(first), Counter(second)
    expected = sum(left[label] * right[label] for label in left) / (n * n)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def gwet_ac1(first: Sequence[Hashable], second: Sequence[Hashable]) -> float | None:
    """Gwet's AC1, less sensitive than kappa to very unequal category prevalence."""
    observed = percent_agreement(first, second)
    n = len(first)
    pooled = Counter(first)
    pooled.update(second)
    if len(pooled) < 2:
        return None
    expected = sum((v / (2 * n)) * (1 - v / (2 * n)) for v in pooled.values()) / (len(pooled) - 1)
    return (observed - expected) / (1 - expected)


def krippendorff_alpha(
    units: Sequence[Sequence[float | str | None]], level: str = "nominal"
) -> float | None:
    """Krippendorff's alpha for units coded by two or more coders, gaps allowed.

    ``units[u]`` holds the values that the coders gave to unit u (None = missing).
    Levels: nominal, ordinal, interval. Returns None when the data do not vary.
    """
    if level not in {"nominal", "ordinal", "interval"}:
        raise ValueError("unsupported measurement level")
    pairable = [[v for v in unit if v is not None] for unit in units]
    pairable = [unit for unit in pairable if len(unit) >= 2]
    coincidences: defaultdict[tuple[object, object], float] = defaultdict(float)
    for unit in pairable:
        weight = 1 / (len(unit) - 1)
        for i, first in enumerate(unit):
            for j, second in enumerate(unit):
                if i != j:
                    coincidences[(first, second)] += weight
    margins: defaultdict[object, float] = defaultdict(float)
    for (first, _), value in coincidences.items():
        margins[first] += value
    n = sum(margins.values())
    values = sorted(margins) if level != "nominal" else list(margins)  # type: ignore[type-var]
    if n <= 1 or len(values) < 2:
        return None
    position = {value: index for index, value in enumerate(values)}

    def distance(first: object, second: object) -> float:
        if first == second:
            return 0.0
        if level == "nominal":
            return 1.0
        if level == "interval":
            return (float(first) - float(second)) ** 2  # type: ignore[arg-type]
        low, high = sorted((position[first], position[second]))
        between = sum(margins[values[k]] for k in range(low, high + 1))
        return (between - (margins[first] + margins[second]) / 2) ** 2

    observed = sum(value * distance(a, b) for (a, b), value in coincidences.items())
    expected = sum(
        margins[a] * margins[b] * distance(a, b) for a in values for b in values if a != b
    ) / (n - 1)
    return None if expected == 0 else 1 - observed / expected


def measurement_error(units: Sequence[Sequence[float | None]]) -> dict[str, Any] | None:
    """How far apart raters put the same units (Bland & Altman 1986; de Vet et al. 2006).

    ``units[u]`` holds the score of each rater for unit u, always in the same order (None = missing).
    SEM = SD of the differences between two raters / √2, and two units differ when their scores
    are further apart than 1.96 · √2 · SEM. With more than two raters the variances of every pair
    are pooled, which with complete data equals the residual of a units × raters analysis of
    variance; the limits of agreement need one direction, so they are given for two raters only.
    """
    known = [unit for unit in units if sum(v is not None for v in unit) >= 2]
    raters = max((len(unit) for unit in known), default=0)
    pairs = [
        [second - first for unit in known if (first := unit[i]) is not None and (second := unit[j]) is not None]
        for i, j in combinations(range(raters), 2)
    ]
    pairs = [differences for differences in pairs if len(differences) >= 2]
    if not pairs:
        return None
    means = [sum(differences) / len(differences) for differences in pairs]
    spread = sum((d - mean) ** 2 for differences, mean in zip(pairs, means, strict=True) for d in differences)
    deviation = math.sqrt(spread / sum(len(differences) - 1 for differences in pairs))
    result: dict[str, Any] = {"texts": len(known), "deviation": deviation, "sem": deviation / math.sqrt(2),
                              "difference": 1.959964 * deviation, "bias": None, "limits": None}
    if raters == 2:
        result |= {"bias": means[0], "limits": [means[0] - 1.959964 * deviation, means[0] + 1.959964 * deviation]}
    return result


# --------------------------------------------------------------------------- #
# Multivariate exploration
# --------------------------------------------------------------------------- #


def burrows_delta(
    profiles: Mapping[str, Mapping[str, float]], features: Sequence[str], *, cosine: bool = False
) -> dict[tuple[str, str], float]:
    """Burrows' (2002) Delta, or Cosine Delta (Smith & Aldridge 2011), between texts.

    ``profiles`` maps each text to relative feature frequencies.
    """
    names = list(profiles)
    scores: dict[str, list[float]] = {name: [] for name in names}
    for feature in features:
        values = [profiles[name].get(feature, 0.0) for name in names]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1))
        if sd == 0:
            continue
        for name, value in zip(names, values, strict=True):
            scores[name].append((value - mean) / sd)
    result: dict[tuple[str, str], float] = {}
    for first, second in combinations(names, 2):
        x, y = scores[first], scores[second]
        if not x:
            result[(first, second)] = 0.0
        elif cosine:
            norm = math.sqrt(sum(v * v for v in x)) * math.sqrt(sum(v * v for v in y))
            dot = sum(p * q for p, q in zip(x, y, strict=True))
            result[(first, second)] = 1 - dot / norm if norm else 1.0
        else:
            result[(first, second)] = sum(abs(p - q) for p, q in zip(x, y, strict=True)) / len(x)
    return result


def average_linkage(
    names: Sequence[str], distances: Mapping[tuple[str, str], float]
) -> list[dict[str, Any]]:
    """Agglomerative clustering (UPGMA); returns the merge history."""

    def distance(a: str, b: str) -> float:
        return distances.get((a, b), distances.get((b, a), 0.0))

    clusters: list[tuple[str, ...]] = [(name,) for name in names]
    merges: list[dict[str, Any]] = []
    while len(clusters) > 1:
        best = min(
            (
                (sum(distance(x, y) for x in a for y in b) / (len(a) * len(b)), i, j)
                for (i, a), (j, b) in combinations(enumerate(clusters), 2)
            ),
        )
        height, i, j = best
        merges.append({"left": list(clusters[i]), "right": list(clusters[j]), "height": height})
        merged = clusters[i] + clusters[j]
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)] + [merged]
    return merges


def correspondence_analysis(
    table: Sequence[Sequence[float]], dimensions: int = 2, iterations: int = 500
) -> dict[str, Any] | None:
    """Simple correspondence analysis by power iteration on the smaller cross-product.

    Returns principal coordinates for rows and columns and the inertia they explain.
    """
    rows, columns, total = _margins(table)
    if total <= 0 or len(rows) < 2 or len(columns) < 2 or 0 in rows or 0 in columns:
        return None
    r, c = [v / total for v in rows], [v / total for v in columns]
    s = [
        [(table[i][j] / total - r[i] * c[j]) / math.sqrt(r[i] * c[j]) for j in range(len(c))]
        for i in range(len(r))
    ]
    inertia = sum(v * v for row in s for v in row)
    if inertia <= 1e-12:
        return None
    m = len(c)
    cross = [[sum(row[a] * row[b] for row in s) for b in range(m)] for a in range(m)]
    row_axes: list[list[float]] = []
    column_axes: list[list[float]] = []
    explained: list[float] = []
    rng = random.Random(7)
    for _ in range(min(dimensions, len(r) - 1, m - 1)):
        vector = [rng.random() + 0.1 for _ in range(m)]
        value = 0.0
        for _ in range(iterations):
            product = [sum(cross[a][b] * vector[b] for b in range(m)) for a in range(m)]
            norm = math.sqrt(sum(v * v for v in product))
            if norm < 1e-14:
                break
            updated = [v / norm for v in product]
            converged = sum(abs(x - y) for x, y in zip(updated, vector, strict=True)) < 1e-12
            vector, value = updated, norm
            if converged:
                break
        if value < 1e-12:
            break
        singular = math.sqrt(value)
        u = [sum(s[i][j] * vector[j] for j in range(m)) / singular for i in range(len(r))]
        row_axes.append([u[i] * singular / math.sqrt(r[i]) for i in range(len(r))])
        column_axes.append([vector[j] * singular / math.sqrt(c[j]) for j in range(m)])
        explained.append(value / inertia)
        cross = [[cross[a][b] - value * vector[a] * vector[b] for b in range(m)] for a in range(m)]
    return {
        "rows": [[axis[i] for axis in row_axes] for i in range(len(r))],
        "columns": [[axis[j] for axis in column_axes] for j in range(m)],
        "explained": explained, "total_inertia": inertia,
    }


# --------------------------------------------------------------------------- #
# Outcomes and time to event (Kaplan & Meier 1958; Mantel 1966; Cox 1972; Hanley & McNeil 1982)
# --------------------------------------------------------------------------- #


def _solve(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    """Gaussian elimination with partial pivoting; raises on a singular system."""
    n = len(vector)
    rows = [[*map(float, matrix[i]), float(vector[i])] for i in range(n)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda i: abs(rows[i][column]))
        if abs(rows[pivot][column]) < 1e-12:
            raise ValueError("the predictors are collinear or constant")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for i in range(n):
            if i != column:
                factor = rows[i][column] / rows[column][column]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[column], strict=True)]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def _inverse_diagonal(matrix: Sequence[Sequence[float]]) -> list[float]:
    n = len(matrix)
    return [_solve(matrix, [1.0 if i == j else 0.0 for i in range(n)])[j] for j in range(n)]


def _estimates(beta: Sequence[float], variances: Sequence[float], names: Sequence[str], ratio: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for name, b, variance in zip(names, beta, variances, strict=True):
        error = math.sqrt(max(0.0, variance))
        z = b / error if error else 0.0
        result.append({"term": name, "coefficient": b, "error": error, "z": z, "p": 2 * normal_sf(abs(z)),
                       ratio: math.exp(b), "low": math.exp(b - 1.959964 * error), "high": math.exp(b + 1.959964 * error)})
    return result


def logistic_regression(
    predictors: Sequence[Sequence[float]], outcomes: Sequence[int], names: Sequence[str], firth: bool = False, iterations: int = 500
) -> dict[str, Any]:
    """Binary logistic regression by Newton-Raphson, with odds ratios and Wald intervals.

    firth: with Firth's (1993) correction, which has a solution even when a predictor separates
    the outcomes. With one yes/no predictor it equals adding half a case to each cell.
    """
    if len(predictors) != len(outcomes) or not outcomes or set(outcomes) != {0, 1}:
        raise ValueError("both outcomes must be present, one per case")
    x = [[1.0, *map(float, row)] for row in predictors]
    k = len(x[0])
    beta, leverage = [0.0] * k, [0.0] * len(x)

    def weighted(weights: Sequence[float]) -> list[list[float]]:
        return [[sum(row[i] * row[j] * w for row, w in zip(x, weights, strict=True)) for j in range(k)] for i in range(k)]

    for _ in range(iterations):
        fitted = [1 / (1 + math.exp(-max(-35.0, min(35.0, sum(b * v for b, v in zip(beta, row, strict=True)))))) for row in x]
        weights = [p * (1 - p) for p in fitted]
        if firth:
            plain = weighted(weights)
            leverage = [w * sum(a * b for a, b in zip(row, _solve(plain, row), strict=True)) for row, w in zip(x, weights, strict=True)]
        gradient = [sum(row[j] * (y - p + h * (0.5 - p)) for row, y, p, h in zip(x, outcomes, fitted, leverage, strict=True)) for j in range(k)]
        information = weighted([w * (1 + h) for w, h in zip(weights, leverage, strict=True)])
        step = _solve(information, gradient)
        beta = [b + s for b, s in zip(beta, step, strict=True)]
        if max(map(abs, beta)) > 30:
            raise ValueError("a predictor separates the outcomes completely")
        if max(map(abs, step)) < 1e-9:
            break
    else:
        raise ValueError("the model did not converge")
    return {"terms": _estimates(beta, _inverse_diagonal(information), ["(intercept)", *names], "odds_ratio"),
            "fitted": fitted, "n": len(x), "events": sum(outcomes), "events_per_predictor": min(sum(outcomes), len(x) - sum(outcomes)) / max(1, k - 1)}


def roc_curve(scores: Sequence[float], outcomes: Sequence[int]) -> dict[str, Any]:
    """ROC curve, AUC with Hanley-McNeil interval and the cut-off of Youden's index."""
    positives, negatives = sum(outcomes), len(outcomes) - sum(outcomes)
    if len(scores) != len(outcomes) or not positives or not negatives:
        raise ValueError("both outcomes must be present, one per score")
    points = []
    for cut in sorted(set(scores), reverse=True):
        tp = sum(1 for s, y in zip(scores, outcomes, strict=True) if y and s >= cut)
        fp = sum(1 for s, y in zip(scores, outcomes, strict=True) if not y and s >= cut)
        points.append({"cut": cut, "sensitivity": tp / positives, "specificity": 1 - fp / negatives,
                       "ppv": tp / (tp + fp), "npv": (negatives - fp) / (len(scores) - tp - fp) if len(scores) > tp + fp else None})
    left = [s for s, y in zip(scores, outcomes, strict=True) if y]
    right = [s for s, y in zip(scores, outcomes, strict=True) if not y]
    auc = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in left for b in right) / (positives * negatives)
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    error = math.sqrt(max(0.0, (auc * (1 - auc) + (positives - 1) * (q1 - auc * auc) + (negatives - 1) * (q2 - auc * auc)) / (positives * negatives)))
    best = max(points, key=lambda p: p["sensitivity"] + p["specificity"])
    return {"auc": auc, "low": max(0.0, auc - 1.959964 * error), "high": min(1.0, auc + 1.959964 * error),
            "points": points, "best": best, "positives": positives, "negatives": negatives}


def kaplan_meier(times: Sequence[float], events: Sequence[int]) -> dict[str, Any]:
    """Share of units where the event has not happened yet, with censored units allowed."""
    if len(times) != len(events) or not times:
        raise ValueError("each unit needs a time and an event indicator")
    survival, variance, median = 1.0, 0.0, None
    steps: list[dict[str, float]] = []
    for time in sorted({t for t, e in zip(times, events, strict=True) if e}):
        at_risk = sum(1 for t in times if t >= time)
        happened = sum(1 for t, e in zip(times, events, strict=True) if e and t == time)
        survival *= 1 - happened / at_risk
        if at_risk > happened:
            variance += happened / (at_risk * (at_risk - happened))
        low = high = survival
        if 0 < survival < 1:
            # Log-log interval, which stays between 0 and 1.
            width = 1.959964 * math.sqrt(variance) / abs(math.log(survival))
            low, high = survival ** math.exp(width), survival ** math.exp(-width)
        steps.append({"time": time, "at_risk": at_risk, "events": happened, "survival": survival, "low": low, "high": high})
        if median is None and survival <= 0.5:
            median = time
    return {"steps": steps, "median": median, "n": len(times), "events": sum(events), "censored": len(times) - sum(events)}


def cumulative_incidence(times: Sequence[float], events: Sequence[int]) -> dict[str, Any]:
    """Share of all the units where the event has already happened, when each one was followed to its end.

    A unit that ends without the event will never have it: its end is a competing event, not censoring
    (Austin, Lee & Fine 2016). With nothing censored the estimate is this share, with a Wilson interval.
    """
    if len(times) != len(events) or not times:
        raise ValueError("each unit needs a time and an event indicator")
    happened, half = 0, None
    steps: list[dict[str, float]] = []
    for time in sorted({t for t, e in zip(times, events, strict=True) if e}):
        new = sum(1 for t, e in zip(times, events, strict=True) if e and t == time)
        happened += new
        low, high = wilson_interval(happened, len(times))
        steps.append({"time": time, "at_risk": sum(1 for t in times if t >= time), "events": new,
                      "share": happened / len(times), "low": low, "high": high})
        if half is None and 2 * happened >= len(times):
            half = time
    return {"steps": steps, "half": half, "n": len(times), "events": happened}


def log_rank(groups: Sequence[tuple[Sequence[float], Sequence[int]]]) -> dict[str, float]:
    """Log-rank test for two groups of (times, events)."""
    if len(groups) != 2:
        raise ValueError("the log-rank test compares two groups")
    (t1, e1), (t2, e2) = groups
    observed = expected = variance = 0.0
    for time in sorted({t for t, e in zip([*t1, *t2], [*e1, *e2], strict=True) if e}):
        n1, n2 = sum(1 for t in t1 if t >= time), sum(1 for t in t2 if t >= time)
        d1 = sum(1 for t, e in zip(t1, e1, strict=True) if e and t == time)
        d = d1 + sum(1 for t, e in zip(t2, e2, strict=True) if e and t == time)
        n = n1 + n2
        observed += d1
        expected += d * n1 / n
        if n > 1:
            variance += d * (n1 / n) * (n2 / n) * (n - d) / (n - 1)
    statistic = (observed - expected) ** 2 / variance if variance else 0.0
    return {"statistic": statistic, "p": chi2_sf(statistic, 1), "observed": observed, "expected": expected}


def cox_regression(
    times: Sequence[float], events: Sequence[int], predictors: Sequence[Sequence[float]], names: Sequence[str],
    iterations: int = 50,
) -> dict[str, Any]:
    """Cox proportional hazards with Efron's handling of ties; hazard ratios and intervals."""
    if not times or not len(times) == len(events) == len(predictors) or not sum(events):
        raise ValueError("each unit needs time, event and predictors, and some event must occur")
    k = len(names)
    beta = [0.0] * k
    x = [list(map(float, row)) for row in predictors]
    moments = [time for time in sorted(set(times)) if any(e and t == time for t, e in zip(times, events, strict=True))]
    for _ in range(iterations):
        weights = [math.exp(max(-35.0, min(35.0, sum(b * v for b, v in zip(beta, row, strict=True))))) for row in x]
        gradient = [0.0] * k
        information = [[0.0] * k for _ in range(k)]
        for time in moments:
            risk = [i for i, t in enumerate(times) if t >= time]
            dead = [i for i in risk if times[i] == time and events[i]]
            for j in range(k):
                gradient[j] += sum(x[i][j] for i in dead)
            for number in range(len(dead)):
                share = number / len(dead)
                w = {i: weights[i] * (1 - share if times[i] == time and events[i] else 1) for i in risk}
                total = sum(w.values())
                mean = [sum(w[i] * x[i][j] for i in risk) / total for j in range(k)]
                for a in range(k):
                    gradient[a] -= mean[a]
                    for b in range(k):
                        information[a][b] += sum(w[i] * x[i][a] * x[i][b] for i in risk) / total - mean[a] * mean[b]
        step = _solve(information, gradient)
        beta = [b + s for b, s in zip(beta, step, strict=True)]
        if max(map(abs, beta)) > 30:
            raise ValueError("a predictor separates the outcomes completely")
        if max(map(abs, step)) < 1e-9:
            break
    else:
        raise ValueError("the model did not converge")
    return {"terms": _estimates(beta, _inverse_diagonal(information), names, "hazard_ratio"), "n": len(times), "events": sum(events)}


def significance_label(p: float) -> str:
    return "p<0.0001" if p < 0.0001 else f"p={p:.4f}"
