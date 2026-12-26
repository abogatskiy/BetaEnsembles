"""All n = beta/2 > 0. With s' = s exp(2 pi i n) and u^up, u^dn the continuations over i and below -i (from z > 0 to z < 0):
   (u(s') - s' u(s')^up)/(1-s')^2 = (u(s) - s u(s)^dn)/(1-s)^2.          (*)
Checked block by block (the lam-dependence of a block commutes with the continuation).
Also: is N_k = (1 - s M_k) L_k(s) (1 - s M_{k-1})^(-1) free of s, where V_k = L_k(s) V_{k-1}?"""
import mpmath as mp
from blocks import Solution


def transfer(n, s, k):
    """V_k = L V_{k-1}, k >= 2, from the matching used in blocks.py."""
    g, rg, h = mp.gamma, mp.rgamma, mp.mpf(1) / 2
    co = lambda l: (g(h) * g(l + h) * rg((l + 1) / 2) ** 2, g(h) * g(-l - h) * rg(-l / 2) ** 2,
                    g(1 + h) * g(l + h) * rg(1 + l / 2) ** 2, g(1 + h) * g(-l - h) * rg((1 - l) / 2) ** 2)
    p1, p2 = k * n, -(k - 1) * n - 1
    _, de, _, do = co((k - 1) * n); ge, _, go, _ = co(k * n)
    D = mp.matrix([[de, do], [de, -do]])
    c = g(p1) * rg(p1 - p2)
    G = mp.matrix([[c * g(p2 - p1) * rg(p2), 0], [s * c * g(1 - p2) * rg(1 + p1 - p2), -g(1 + p2 - p1) * rg(1 - p1) * g(1 - p2) * rg(1 + p1 - p2)]])
    return mp.matrix([[1 / (2 * ge), 1 / (2 * ge)], [1 / (2 * go), -1 / (2 * go)]]) * G * D


if __name__ == "__main__":
    mp.mp.dps = 40; one = mp.eye(2); top = lambda A: max(abs(x) for x in A)
    for n in (mp.sqrt(2), mp.sqrt(mp.mpf(1) / 3), mp.mpf("1.5") + mp.mpf(10) ** -15, mp.pi):
        for s in (mp.mpf("0.4"), mp.mpc("-0.3", "0.8")):
            t = s * mp.exp(2j * mp.pi * n); K = 8
            V, W = Solution(n, s, K, 0), Solution(n, t, K, 0); err = err0 = 0; ctl = []
            for k in range(K):
                up, dn = V.mono[k][0], V.mono[k][1] ** -1
                a = (one - t * up) * mp.matrix(W.vec[k]) / (1 - t) ** 2; b = (one - s * dn) * mp.matrix(V.vec[k]) / (1 - s) ** 2
                err = max(err, top(a - b) / top(b)); c = (one - t * dn) * mp.matrix(W.vec[k]) / (1 - t) ** 2; ctl.append(top(c - b) / top(b))
            dev = []
            for k in range(2, K):
                N = [(one - x * V.mono[k][0]) * transfer(n, x, k) * (one - x * V.mono[k - 1][0]) ** -1 for x in (s, t, mp.mpf("0.17"))]
                dev.append(top(N[0] - N[2]) / top(N[0]))
            print("n=%s s=%s : relation (*) error %s (control with up=dn: %s) | s-dependence of N_k %s" % (mp.nstr(n, 5), mp.nstr(s, 3), mp.nstr(err, 2), mp.nstr(max(ctl), 2), mp.nstr(max(dev), 2)))
