"""F_beta for all beta > 0 from its values at even beta, by Newton's interpolation series in beta/2.

The series loses about 2^m in precision at step m, so F_{2n} is computed by Taylor steps with 60 digits (errors also grow like exp(pi x n)).
The coefficients U, h of the beta = 2 problem do not depend on n: they are expanded once for all n."""
import sys
import gmpy2
import numpy as np
from gmpy2 import mpfr
from even_beta import _operators, plain_powers

gmpy2.get_context().precision = 200
ORDER, RATIO = 90, mpfr("0.3")
ZERO, ONE = mpfr(0), mpfr(1)


def _horner(c, x):
    out = c[-1]
    for v in c[-2::-1]:
        out = out * x + v
    return out


def _times_lam(c, centre):
    out = centre * c
    out[1:] += c[:-1]
    return out


def background(s, stop):
    """Taylor expansions, at consecutive centres, of what enters the r-system: lam h, lam U, a, q."""
    k = (1 - mpfr(s)) / gmpy2.const_pi()
    centre, state, steps = ZERO, (-k, -k, None), []
    while centre < stop:
        U, h, U2 = (np.full(ORDER + 1, ZERO, dtype=object) for _ in range(3))
        U[0], h[0] = state[:2]
        if centre:
            U[1] = state[2]
        for m in range(ORDER):
            U2[m] = U[: m + 1] @ U[m::-1]
            h[m + 1] = -U2[m] / (m + 1)
            # lam U'' + 2 U' = 2 lam U^3 - 2 h U - lam U
            g = 2 * (U2[: m + 1] @ U[m::-1]) - U[m]
            g1 = (2 * (U2[:m] @ U[m - 1 :: -1]) - U[m - 1]) if m > 1 else ((2 * U2[0] * U[0] - U[0]) if m else ZERO)
            right = centre * g + g1 - 2 * (h[: m + 1] @ U[m::-1])
            if not centre:
                U[m + 1] = right / ((m + 2) * (m + 1))
            elif m + 2 <= ORDER:
                U[m + 2] = (right / (m + 1) - (m + 2) * U[m + 1]) / (centre * (m + 2))
        U2[ORDER] = U @ U[::-1]
        lU = _times_lam(U, centre)
        q = np.append(lU[1:] * np.arange(1, ORDER + 1), ZERO)
        a = _times_lam(U2, centre) - h
        radius = min(abs(U[j]) ** (-ONE / j) for j in range(ORDER - 6, ORDER - 1) if U[j])
        step = min(RATIO * radius, centre / 2) if centre else RATIO * radius
        steps.append((centre, step, U, h, [_times_lam(h, centre), lU, a, q]))
        dU = U[1:] * np.arange(1, ORDER + 1)
        state = (_horner(U, step), _horner(h, step), _horner(dU, step))
        centre += step
    return steps


def even_value(n, x, steps):
    """F_{2n}(x; s). The first step uses powers of lam y, the later ones powers of y."""
    lam = gmpy2.const_pi() * n * mpfr(str(x))
    m1, m2, ops = _operators(n)
    *_, degree, B0, B1, AU, Aa, Aq = plain_powers(n)
    size = m1 + m2
    A0 = ops["A0"]
    entries = lambda A: [(i, j, int(A[i, j])) for i, j in zip(*np.nonzero(A))]
    e2, e0, e1, coupled = entries(ops["A2"]), entries(B0), entries(B1), [entries(A) for A in (AU, Aa, Aq)]
    for centre, step, U, h, (lh, lU, a, q) in steps:
        series = (lU, a, q) if centre else (lU, _times_lam(a, ZERO), _times_lam(q, ZERO))
        d = np.full((ORDER + 1, size), ZERO, dtype=object)
        d[0] = v if centre else [ONE] + [ZERO] * (size - 1)
        for m in range(ORDER + (not centre)):
            past = d[m::-1]
            right = lh[: m + 1] @ past
            for c, table in zip(series, coupled):
                w = c[: m + 1] @ past
                for i, j, e in table:
                    right[i] += e * w[j]
            if centre:
                w = centre * d[m] + (d[m - 1] if m else 0)
                for i, j, e in e1:
                    right[i] += e * w[j]
                for i, j, e in e0:
                    right[i] += e * d[m, j]
                d[m + 1] = (right / n - m * d[m]) / (centre * (m + 1))
            elif m:             # regular singular point: (n m - A0) d_m = right
                if m > 1:
                    for i, j, e in e2:
                        right[i] += e * d[m - 2, j]
                for i in range(size):
                    low = int(A0[i, i - 1]) * d[m, i - 1] if i else 0
                    d[m, i] = (right[i] + low) / (n * m - int(A0[i, i]))
        last = lam <= centre + step
        t = lam - centre if last else step
        v = _horner(d, t)
        if not centre:
            v = v * np.array([t ** int(j) for j in degree], dtype=object)
        if last:
            break
    v = v / np.array([lam ** int(j) for j in degree], dtype=object)
    U, h = _horner(U, t), _horner(h, t)
    b, q, a = lam * U, _horner(q, t), lam * U * U - h
    f, g = [ONE], [ZERO]
    at = lambda L, j: L[j] if j >= 0 else ZERO
    for j in range(1, m2):
        g.append(-(lam**2 * (at(g, j - 2) + (j - 3) * at(g, j - 3)) + b * f[j - 1] + lam * (q * at(f, j - 2) - a * at(g, j - 2)) + (j - 1) * g[j - 1]))
        f.append(-((j - 2) * lam**2 * at(f, j - 2) + b * g[j] + lam * (a * f[j - 1] - q * g[j - 1])) / j)
    return sum(v[i] * f[i] for i in range(m1)) + sum(v[m1 + i] * g[i] for i in range(m2))


def differences(row):
    out = []
    while row:
        out.append(row[0])
        row = [v - u for u, v in zip(row, row[1:])]
    return out


def newton(D, beta):
    """Partial sums of sum_m binom(beta/2 - 1, m) Delta^m F_2."""
    z, c, total, sums = gmpy2.mpc(beta) / 2 - 1, ONE, ZERO, []
    for m, delta in enumerate(D):
        total += c * delta
        sums.append(total)
        c *= (z - m) / (m + 1)
    return sums


def newton_derivative(D):
    """Partial sums of dF_beta/dbeta at beta = 2, i.e. (1/2) sum_{m>=1} (-1)^(m-1) Delta^m F_2 / m."""
    total, sums = ZERO, [ZERO]
    for m, d in enumerate(D[1:], 1):
        total += (-1) ** (m - 1) * d / (2 * m)
        sums.append(total)
    return sums


if __name__ == "__main__":
    from direct_solver import generating_function as direct

    count = int(sys.argv[1]) if len(sys.argv) > 1 else 21
    marks = [m for m in (3, 5, 10, 15, 20) if m < count]
    show = lambda S, ref: " ".join("%.1e" % abs(complex(S[m]) - ref) for m in marks)
    print("errors of the partial sums up to m =", marks)
    for x, s in ((0.5, 0.4), (0.5, 0.0)):
        steps = background(str(s), gmpy2.const_pi() * count * mpfr(str(x)))
        D = differences([even_value(n, x, steps) for n in range(1, count + 1)])
        num = lambda beta: complex(direct(np.array([x]), 1 - s, beta, step=0.08, time_step=0.04)[0])
        print("x=%.1f s=%.1f" % (x, s))
        # The error is O(m^(delta - Re beta/2)) with a constant growing with |Im beta|:
        # at beta = 0.5+10j it has not started to decrease at m = 20, so that case tests nothing.
        for beta in (1, 3, 5, 1 + 4j, 0.5 + 10j):
            ref = num(beta)
            print("  beta=%-9s F=%.8f%+.8fi |F|=%.4f " % (beta, ref.real, ref.imag, abs(ref)), show(newton(D, beta), ref))
        e = 0.05
        ref = (8 * (num(2 + e) - num(2 - e)) - (num(2 + 2 * e) - num(2 - 2 * e))) / (12 * e)
        print("  dF/dbeta at 2 = %.8f " % ref.real, show(newton_derivative(D), ref), flush=True)
