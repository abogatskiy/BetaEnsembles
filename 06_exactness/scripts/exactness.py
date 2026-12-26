"""F_beta(x;s) = sum_k M_beta(b+k;x) (Theorem thm:main).
Modes: Borel-Pade sum of the formal series, with amplitude C_beta(c)^2; nothing is fitted. Reference: backward.py at two step sizes.
Control: the same partial sums against F at a nearby beta.
Run: OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python exactness.py"""
import time
from mpmath import mp, mpf, mpc
from backward import generating_function

mp.dps = 80
ORDER = 60


def coefficients(a, c, order):
    """c_i(a,c) = v_i(0); v_i are trigonometric polynomials stored as {frequency: coefficient}."""
    def D2(v):
        return {m: -(m - c)**2 * x for m, x in v.items()}

    def pv(v):                                   # (1 - cos) v
        out = {}
        for m, x in v.items():
            for k, f in ((m, 1), (m - 1, -0.5), (m + 1, -0.5)):
                out[k] = out.get(k, 0) + f * x
        return out

    v, result = {0: mpf(1)}, [mpf(1)]
    for i in range(order):
        rhs = pv(D2(v))
        new = {}
        for m in set(rhs) | set(v):
            r = -(a * c * c + i) * v.get(m, 0) - a * rhs.get(m, 0)
            if m:
                new[m] = r / (1j * m)
        new[0] = 0
        new[0] = -a * pv(D2(new)).get(0, 0) / (i + 1)
        v = new
        result.append(sum(v.values()))
    return result


def amplitude(n, c):
    """C_beta(c)^2, beta = 2n."""
    def term(j):
        g = mp.loggamma
        return 2*g(1 + n*j) - g(1 + n*j + c) - g(1 + n*j - c) + (c*c/n) * mp.log1p(mpf(1)/j)
    with mp.workdps(30):
        total = -mp.loggamma(1 + c) - mp.loggamma(1 - c) + mp.nsum(term, [1, mp.inf])
    return mp.exp(2 * total)


def mode(beta, c, x):
    a, sigma = 4 / beta, 2 * mp.pi * x
    cs = coefficients(a, c, ORDER)
    borel = [cs[i + 1] / mp.factorial(i) for i in range(ORDER - 1)]
    p, q = mp.pade(borel, (ORDER - 2) // 2, (ORDER - 2) // 2)
    p, q = p[::-1], q[::-1]
    theta = 0 if abs(mp.re(c)) < mpf('0.25') else mp.sign(mp.re(c))
    ray = mp.expj(theta)
    with mp.workdps(30):
        integral = mp.quad(lambda r: mp.exp(-sigma*r*ray) * mp.polyval(p, r*ray) / mp.polyval(q, r*ray) * ray,
                           [0, 0.5, 1, 2, 4, 8, 16, 32, 80 / (sigma * mp.cos(theta))])
    return amplitude(beta/2, c) * mp.expj(-c*sigma) * sigma**(-a*c*c) * (1 + integral)


if __name__ == "__main__":
    x, s, start = mpf('0.5'), 0.4, time.time()
    b = mpc(0, mp.log(mpf('0.4')) / (2 * mp.pi))
    golden = (1 + mp.sqrt(5)) / 2
    for label, beta in (("3/2", mpf('1.5')), ("sqrt2", mp.sqrt(2)), ("2/golden", 2 / golden),
                        ("3", mpf(3)), ("2sqrt2", 2 * mp.sqrt(2)), ("5", mpf(5))):
        F, F2 = (generating_function([0.5], s, float(beta), h, h)[0] for h in (0.02, 0.03))
        other = generating_function([0.5], s, float(beta) * 1.05, 0.02, 0.02)[0]
        print(f"beta={label}: F={F:.12f}, change of step {abs(F - F2):.1e}", flush=True)
        total = 0
        for k in range(4):
            for c in {b + k, b - k}:
                total += mode(beta, c, x)
            print(f"   |k|<={k}: |sum-F|={float(abs(total - F)):.2e}   control: {float(abs(total - other)):.2e}"
                  f"   ({time.time() - start:.0f}s)", flush=True)
