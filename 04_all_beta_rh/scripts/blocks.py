"""The solution u of  n u_lam = -w u_z + (w u_z)_z / lam,  w = 1 + z^2, n = beta/2,  as a sum over families
   u = sum_k lam^(mu_k) sum_j lam^j [a_kj(z) P_k + b_kj(z) w P_k'],   (w P_k')' = l_k (l_k + 1) P_k,  l_k = k n,  mu_k = l_k (l_k + 1)/n,
with a_kj, b_kj polynomials. P_k = X_k E + Y_k O (even and odd Legendre functions of i z). Matching at lam z = O(1) gives X_k, Y_k.
The monodromy group around z = i, -i acts on family k by explicit 2x2 matrices. Everything is for n not rational; rational n is a limit."""
import mpmath as mp


def polys(n, L, J):
    """a_j, b_j for j <= J as coefficient lists (parity j and j - 1)."""
    out = [({0: mp.mpf(1)}, {})]
    for j in range(1, J + 1):
        A, B = out[-1]
        ia, ib = list(range(j % 2, j + 1, 2)), list(range((j - 1) % 2, j, 2))
        size = len(ia) + len(ib); N = L + n * j
        M, r = mp.zeros(size), mp.zeros(size, 1)
        rowP, rowS = {d: i for i, d in enumerate(ia)}, {d: len(ia) + i for i, d in enumerate(ib)}
        def add(row, d, col, val):
            if d in row: M[row[d], col] += val
            elif val: top[(id(row), d, col)] = top.get((id(row), d, col), 0) + val
        top = {}
        for c, m in enumerate(ia):                        # a = z^m
            # P: (w a')' + L a - N a ; S: 2 a'
            if m > 1: add(rowP, m - 2, c, m * (m - 1))
            add(rowP, m, c, m * (m + 1) + L - N)
            if m: add(rowS, m - 1, c, 2 * m)
        for i, m in enumerate(ib):                        # b = z^m
            c = len(ia) + i
            # P: L (w b)' + L w b' ; S: L b + (w b')' - N b
            if m: add(rowP, m - 1, c, 2 * m * L)
            add(rowP, m + 1, c, (2 * m + 2) * L)
            if m > 1: add(rowS, m - 2, c, m * (m - 1))
            add(rowS, m, c, L - N + m * (m + 1))
        def rhs(row, d, val):
            if d in row: r[row[d]] += val
        for m, v in A.items():                            # P: w (A' + L B) ; S: A + w B'
            if m: rhs(rowP, m - 1, m * v); rhs(rowP, m + 1, m * v)
            rhs(rowS, m, v)
        for m, v in B.items():
            rhs(rowP, m, L * v); rhs(rowP, m + 2, L * v)
            if m: rhs(rowS, m - 1, m * v); rhs(rowS, m + 1, m * v)
        x = mp.lu_solve(M, r)
        out.append(({m: x[i] for i, m in enumerate(ia)}, {m: x[len(ia) + i] for i, m in enumerate(ib)}))
    return out


class Solution:
    def __init__(self, n, s, families=6, J=None):
        self.n = n = mp.mpf(n); s = mp.mpmathify(s); g, rg = mp.gamma, mp.rgamma
        Dp, Dm = -(1 - s) / mp.pi, (1 - s) / mp.pi
        # family 0 is 1 - (1-s) alpha/(2 pi) = (1+s)/2 E + (1-s)/pi O
        self.l, self.vec = [mp.mpf(0)], [((1 + s) / 2, (1 - s) / mp.pi)]
        for k in range(1, families):
            p1, p2 = k * n, -(k - 1) * n - 1
            c = Dp * g(p1) * rg(p1 - p2)                  # coefficient in the value at z = +oo
            Gp = c * g(p2 - p1) * rg(p2)
            Gm = (s * c - Dm * g(1 + p2 - p1) * rg(1 - p1)) * g(1 - p2) * rg(1 + p1 - p2)
            l, h = k * n, mp.mpf(1) / 2
            ge, de = g(h) * g(l + h) * rg((l + 1) / 2) ** 2, g(h) * g(-l - h) * rg(-l / 2) ** 2
            go, do = g(1 + h) * g(l + h) * rg(1 + l / 2) ** 2, g(1 + h) * g(-l - h) * rg((1 - l) / 2) ** 2
            X, Y = (Gp + Gm) / (2 * ge), (Gp - Gm) / (2 * go)
            Dp, Dm = X * de + Y * do, X * de - Y * do
            self.l.append(l); self.vec.append((X, Y))
        # all terms with exponent below that of the first omitted family (poles at rational n cancel between families)
        mu = lambda k: k * (k * n + 1)
        top = mu(families)
        self.poly = [polys(n, l * (l + 1), min(10**6 if J is None else J, int(mp.ceil(top - mu(k) - mp.mpf(10) ** -9)) - 1)) for k, l in enumerate(self.l)]
        self.mono = [self.monodromy(l) for l in self.l]

    @staticmethod
    def monodromy(l):
        """2x2 matrices (acting on coefficient vectors in the basis E, O) of the loops from 0 around i and -i."""
        h, rg = mp.mpf(1) / 2, mp.rgamma
        e1, o1 = mp.gamma(h) * rg(-l / 2) * rg((l + 1) / 2), mp.gamma(1 + h) * rg((1 - l) / 2) * rg(1 + l / 2)
        x = mp.gamma(h) * rg(1 + l / 2) * rg((1 - l) / 2)
        # y = i x e1/o1, with o1 = x/2
        y = 2j * e1
        t = -2j * mp.pi
        up = mp.matrix([[1 + t * e1 * x, t * 1j * o1 * x], [t * e1 * y, 1 + t * 1j * o1 * y]])
        dn = mp.matrix([[1 + t * e1 * x, -t * 1j * o1 * x], [-t * e1 * y, 1 + t * 1j * o1 * y]])
        return up, dn

    def basis(self, lam, z):
        """Rows (value of the E block, value of the O block) for every family."""
        w = 1 + z * z; h = mp.mpf(1) / 2; res = []
        for l, pl in zip(self.l, self.poly):
            F = mp.hyp2f1
            E, O0 = F(-l / 2, (l + 1) / 2, h, -z * z), F((1 - l) / 2, 1 + l / 2, 3 * h, -z * z)
            dE = -2 * z * (-l / 2) * (l + 1) / 2 / h * F(1 - l / 2, (l + 3) / 2, 3 * h, -z * z)
            dO = O0 - 2 * z * z * (1 - l) / 2 * (1 + l / 2) / (3 * h) * F((3 - l) / 2, 2 + l / 2, 5 * h, -z * z)
            a = mp.fsum(lam**j * c * z**m for j, (A, B) in enumerate(pl) for m, c in A.items())
            b = mp.fsum(lam**j * c * z**m for j, (A, B) in enumerate(pl) for m, c in B.items())
            f = lam ** (l * (l + 1) / self.n)
            res.append((f * (a * E + b * w * dE), f * (a * z * O0 + b * w * dO)))
        return res

    def value(self, lam, z):
        return mp.fsum(e * X + o * Y for (e, o), (X, Y) in zip(self.basis(lam, z), self.vec))


if __name__ == "__main__":
    import sys, numpy as np
    from math import pi
    mp.mp.dps = 40
    # check against the backward equation: value at alpha = pi (z = 0) and alpha = pi/2 (z = 1), from a direct solver
    from scipy.integrate import solve_ivp
    def direct(n, s, lam, K=1500):
        """Fourier-Galerkin solution, u = sum c_k e^{i(k-b) alpha}; tridiagonal in k; implicit steps in ln(lam)."""
        from scipy.linalg import solve_banded
        k = np.arange(-K, K + 1); d = 1j * k + np.log(s) / (2 * pi)
        c = ((1 - 1 / s) / d - (1 - s) / (2 * pi) * ((1 - 1 / s) / d**2 - 2 * pi / (s * d))) / (2 * pi)
        t0, t1, N = np.log(1e-6), np.log(lam), 1500
        def A(t):
            # lam u_lam = (lam/n)(2 u_a) + (4/n) sin^2 u_aa
            B = np.zeros((3, len(k)), complex); D2 = d * d
            B[1] = 2 * np.exp(t) / n * d + (4 / n) * .5 * D2; B[0] = -(4 / n) * .25 * D2; B[2] = -(4 / n) * .25 * D2
            return B
        # two-stage SDIRK of order 2 with Richardson extrapolation
        def step(c, t, h):
            gm = 1 - 1 / np.sqrt(2)
            def solve(t, r):
                B = -gm * h * A(t); B[1] += 1
                # rows: B[0,j] multiplies c_j in row j-1
                return solve_banded((1, 1), B, r)
            def app(t, v):
                B = A(t); r = B[1] * v; r[:-1] += B[0][1:] * v[1:]; r[1:] += B[2][:-1] * v[:-1]; return r
            y1 = solve(t + gm * h, c); f1 = (y1 - c) / (gm * h)
            y2 = solve(t + h, c + (1 - gm) * h * f1); return y2
        out = []
        for M in (N, 2 * N):
            v = c.copy(); h = (t1 - t0) / M
            for i in range(M): v = step(v, t0 + i * h, h)
            out.append([np.sum(v * np.exp(d * a)).real for a in (pi, pi / 2)])
        return (4 * np.array(out[1]) - np.array(out[0])) / 3
    for n in (0.73, 1.37, 1.5 + 1e-9):
        S = Solution(n, mp.mpf("0.4"))
        for lam in (1., 2.5):
            v = [float(mp.re(S.value(mp.mpf(lam), mp.mpf(z)))) for z in (0, 1)]
            print("n=%.3f lam=%.1f series" % (n, lam), v, "direct - series", direct(n, .4, lam) - v, flush=True)
