from fractions import Fraction
from math import gcd


def reduce_weights(values):
    common = gcd(*values)
    return {i: n // common for i, n in enumerate(values) if n}


def solve(matrix):

    m, n = len(matrix), len(matrix[0])
    shift = 1 - min(min(row) for row in matrix)
    table = [[v + shift for v in row] + [1] for row in matrix]
    table.append([-1] * n + [0])
    denominator = 1
    nonbasic, basic = list(range(n)), list(range(n, n + m))
    while True:
        candidates = [j for j in range(n) if table[m][j] < 0]
        if not candidates:
            break
        j = min(candidates, key=nonbasic.__getitem__)
        i = min(
            (k for k in range(m) if table[k][j] > 0),
            key=lambda k: (Fraction(table[k][-1], table[k][j]), basic[k]),
        )
        row = table[i]
        pivot = row[j]
        for k, other in enumerate(table):
            if i == k:
                continue
            a = other[j]
            new = [(pivot * old - a * v) // denominator for old, v in zip(other, row)]
            new[j] = -a
            table[k] = new
        row[j], denominator = denominator, pivot
        nonbasic[j], basic[i] = basic[i], nonbasic[j]

    x, y = [0] * n, [0] * m
    for i, variable in enumerate(basic):
        if variable < n:
            x[variable] = table[i][-1]
    for j, variable in enumerate(nonbasic):
        if variable >= n:
            y[variable - n] = table[m][j]
    assert sum(x) == sum(y) == table[m][-1] > 0 and min(x + y) >= 0
    value = Fraction(denominator, sum(x)) - shift
    rows, cols = reduce_weights(y), reduce_weights(x)
    certify(matrix, rows, cols, value)
    return rows, cols, value


def certify(matrix, rows, cols, value):

    assert rows and cols and all(k > 0 for k in (*rows.values(), *cols.values()))
    lower = min(sum(w * matrix[i][j] for i, w in rows.items()) for j in range(len(matrix[0])))
    upper = max(sum(w * row[j] for j, w in cols.items()) for row in matrix)
    assert Fraction(lower, sum(rows.values())) == value == Fraction(upper, sum(cols.values()))
