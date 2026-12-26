"""The functions g_v as irregular Virasoro blocks, in exact arithmetic.
(1) The recursion for c_k^(m) against the definition of the block in the Verma module, coefficient by coefficient.
(2) The null vector equation for the matrix element, and the null vector equation with the two Ward identities,
    become the Kummer equation and the backward equation after the changes of gauge used in the proof."""
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial
import sympy as sp

def kummer(n, v, M):
    def r(j, s):
        d = lambda i: 2*s-n+i
        e = s*(s+1-n)
        if j == -2: return e*(s-n)*(s-1)/(d(-2)*d(-1)*d(0)*d(1))
        if j == -1: return n*(n-2)*e/(d(-2)*d(0)*d(1)*d(2))
        if j == 0: return -2*e*(e+n*n-2*n)/(d(-1)*d(0)*d(2)*d(3))
        if j == 1: return n*(n-2)*e/(d(0)*d(1)*d(2)*d(4))
        return e*(s+1)*(s+2-n)/(d(1)*d(2)*d(3)*d(4))
    c, out = {0: Q(1)}, [Q(1)]
    for m in range(1, M+1):
        c = {k: sum(r(j, n*v+k-j)*c[k-j] for j in range(-2, 3) if k-j in c)/(2*n*m-k*(k+2*n*v+1-n)) for k in range(-2*m, 2*m+1)}
        out.append(sum(c.values()))
    return out

def words(N, mx):
    if N == 0: yield (); return
    for k in range(min(N, mx), 0, -1):
        for p in words(N-k, k): yield (k,)+p

def block(n, v, K, shift=Q(0)):
    """coefficients of lambda^k; the vectors chi_N are found from L_1 and L_2"""
    cc, D0, h = 13-6*n-6/n, -(n-1)**2/(4*n), v+n*v*(v-1)
    @lru_cache(None)
    def act(m, word):
        if not word: return {(): h} if m == 0 else ({} if m > 0 else {(-m,): Q(1)})
        if m < 0 and -m >= word[0]: return {(-m,)+word: Q(1)}
        if m == 0: return {word: h+sum(word)}
        j, rest, out = word[0], word[1:], {}
        for w, x in act(m, rest).items():
            for w2, y in act(-j, w).items(): out[w2] = out.get(w2, 0)+x*y
        for w, x in act(m-j, rest).items(): out[w] = out.get(w, 0)+(m+j)*x
        if m == j: out[rest] = out.get(rest, 0)+cc*Q(m**3-m, 12)
        return out
    chi, lev = {(): Q(1)}, [{(): Q(1)}]
    for N in range(1, K+1):
        B = list(words(N, N)); rows = []
        for k in (1, 2):
            if k > N: continue
            im = [act(k, w) for w in B]
            rows += [[i.get(t, Q(0)) for i in im]+[(h+(k-1)*D0+N-k)*lev[N-k].get(t, Q(0))] for t in words(N-k, N-k)]
        for c in range(len(B)):
            p = next(i for i in range(c, len(rows)) if rows[i][c] != 0)
            rows[c], rows[p] = rows[p], rows[c]
            rows[c] = [x/rows[c][c] for x in rows[c]]
            for i in range(len(rows)):
                if i != c and rows[i][c] != 0:
                    f = rows[i][c]; rows[i] = [a-f*b for a, b in zip(rows[i], rows[c])]
        assert all(x[-1] == 0 for x in rows[len(B):])
        lev.append({w: rows[i][-1] for i, w in enumerate(B)})
    l1, l2 = 1-1/n+shift, 1/(4*n)
    val = [sum((x*l1**w.count(1)*l2**w.count(2) for w, x in L.items() if not w or w[0] <= 2), Q(0)) for L in lev]
    # i^N (-i)^(k-N) = i^k (-1)^(k-N); the factor i^k is taken out
    return [sum(2**N*val[N]*(-l1)**(k-N)/factorial(k-N) for N in range(k+1)) for k in range(K+1)]

K = 10
for n, v in [(Q(13, 7), Q(3, 7)), (Q(5, 3), Q(-2, 11)), (Q(7, 10), Q(9, 13))]:
    g = kummer(n, v, K//2)
    def compare(b): return all(x == 0 for x in b[1::2]) and all((-1)**m*b[2*m] == g[m] for m in range(K//2+1))
    print(f'n={n} v={v}: g_v equals the block through lambda^{K}:', compare(block(n, v, K)),
          '  control, eigenvalue of L_-1 changed:', compare(block(n, v, 4, Q(1, 7))+[0]*(K-4)))

n, E, Y, y, lam, rho = sp.symbols('n E Y y lambda rho')
g = sp.Function('g')
G = Y**(1-n)*sp.exp(-lam*Y/2)*g(lam*Y)
eq = sp.diff(G, Y, 2)+n/Y*sp.diff(G, Y)-n*(E/Y**2+(sp.Rational(1, 2)-1/n)*lam/Y+lam**2/(4*n))*G
t = sp.symbols('t')
h = sp.Function('h')
eq = (eq*Y**2/(Y**(1-n)*sp.exp(-lam*Y/2))).doit().subs(Y, t/lam).doit()
target = t**2*sp.diff(g(t), t, 2)+((2-n)*t-t**2)*sp.diff(g(t), t)-n*E*g(t)
print('matrix element, Kummer equation:', sp.simplify(sp.expand(eq-target).doit()) == 0)

u = sp.Function('u')(y, lam); w = 1+y*y
gauge = w**((1-n)/2)*sp.exp(-lam*y/2)*lam**(-rho)
Psi = gauge*u
S = (sp.Rational(1, 2)-1/n)*lam*Psi-sp.diff(Psi, y)
Df = -sp.I*(lam*sp.diff(Psi, lam)+((1-n*n)/(2*n)+rho)*Psi-y*sp.diff(Psi, y))
d1, d2 = (S+Df)/2, (S-Df)/2
D0 = -(n-1)**2/(4*n)
bpz = -sp.diff(Psi, y, 2)/n+d1/(y-sp.I)+d2/(y+sp.I)+D0*Psi*(1/(y-sp.I)**2+1/(y+sp.I)**2)+lam**2/(4*n)*Psi
back = sp.diff(w*sp.diff(u, y), y)-lam*w*sp.diff(u, y)-n*lam*sp.diff(u, lam)
print('null vector equation, backward equation:', sp.simplify(sp.expand(sp.simplify(-n*w*bpz/gauge-back))) == 0)
