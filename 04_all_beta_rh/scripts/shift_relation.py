"""All n = beta/2 > 0. With s' = s exp(2 pi i n) and u^up, u^dn the continuations over i and below -i (from z > 0 to z < 0):
   (u(s') - s' u(s')^up)/(1-s')^2 = (u(s) - s u(s)^dn)/(1-s)^2.          (*)
Checked block by block (the lam-dependence of a block commutes with the continuation)."""
import mpmath as mp
from blocks import Solution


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
            print("n=%s s=%s : relation (*) error %s (control with up=dn: %s)" % (mp.nstr(n, 5), mp.nstr(s, 3), mp.nstr(err, 2), mp.nstr(max(ctl), 2)))
