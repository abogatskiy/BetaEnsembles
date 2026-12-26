"""Identities for U_omega, with q = omega: closed formula against the recursion (exact, q formal), W_{m+r}=(2-s^r)W_m, U_omega^2=1 for q=+-1."""
from functools import lru_cache
import sympy as sp
s, q = sp.symbols('s q')

@lru_cache(None)
def binom(n, k):                       # Gaussian binomial coefficient as a polynomial in q
    if k < 0 or k > n: return sp.Integer(0)
    if k in (0, n): return sp.Integer(1)
    return sp.expand(binom(n-1, k-1) + q**k * binom(n-1, k))

@lru_cache(None)
def W(m):                              # closed formula, sum over a+k+b=m
    return sp.expand(sum(binom(m, k) * sum(binom(m-k, a) for a in range(m-k+1))
                         * q**(k*(k-1)//2) * (-s)**k for k in range(m+1)))

assert all(sp.expand(s*W(m+1) - W(m) + (1-s)**2 * W(m).subs(s, q*s)) == 0 for m in range(9))
print('recursion, m <= 8: ok')

for r in range(1, 7):
    for p in range(1, r+1):
        if sp.igcd(p, r) != 1: continue
        Phi = sp.cyclotomic_poly(r, q)
        for m in range(7):
            d = sp.expand(W(m+r).subs(q, q**p) - (2-s**r) * W(m).subs(q, q**p))
            assert all(sp.rem(c, Phi, q) == 0 for c in sp.Poly(d, s).coeffs()) if d != 0 else True
    print(f'W_(m+{r}) = (2 - s^{r}) W_m for primitive roots of order {r}, m <= 6: ok')

for root in (1, -1):
    U = lambda f: sp.expand(sum(c * W(k).subs(q, root) for (k,), c in sp.Poly(f, s).terms()))
    assert all(U(U(s**m)) == s**m for m in range(9))
    print(f'U^2 = 1 for q = {root}, degrees <= 8: ok')
