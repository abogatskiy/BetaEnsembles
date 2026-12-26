"""Exact checks (sympy / rational arithmetic).
(1) The recursion for g_i: the mean values make it solvable, and g_i are trigonometric polynomials of degree <= i.
(2) The backward operator in z=sinh y for u and for w d_z u.
(3) Coefficients of g_v: invariance under v -> 1-1/n-v, and r_0 -> -1/8, r_{+-1}->0, r_{+-2}->1/16."""
import sympy as sp
from fractions import Fraction as Fr
import random
k,c,t,z,y,lam,s,n=sp.symbols('kappa c t z y lambda sigma n')
I=sp.I
# (1) Fourier coefficients: dict m->coef
def pD2(g):
    d={m:(I*m-I*c)**2*a for m,a in g.items()}; o={}
    for m,a in d.items():
        for j,b in ((0,1),(1,-sp.Rational(1,2)),(-1,-sp.Rational(1,2))): o[m+j]=o.get(m+j,0)+b*a
    return o
G=[{0:sp.Integer(1)}]; ok=True
for i in range(5):
    g=G[-1]; r=pD2(g); r={m:-(k*a+(i+k*c**2)*g.get(m,0)) for m,a in r.items()}
    ok&=sp.expand(r.get(0,0))==0                      # solvability fixes the mean of g_i
    new={m:sp.expand(a/(I*m)) for m,a in r.items() if m!=0}
    q=pD2(new); mean=k*(q.get(0,0))                   # mean of kappa p D^2 g^perp = -(i+1) gbar
    new[0]=sp.expand(-mean/(i+1)); G.append({m:a for m,a in new.items() if a!=0})
print("solvable at each order:",ok,"; degrees:",[max(abs(m) for m in g) for g in G])
h=[sp.expand(sum(g.values())) for g in G]
print("c_1 =",sp.factor(h[1])); print("c_2 =",sp.factor(h[2]))
# (2)
F=sp.Function('F'); w=1+z**2; sub=lambda e:e.subs(z,sp.sinh(y)).doit()
u=F(sp.asinh(z)); L=sp.diff(w*sp.diff(u,z),z)-lam*w*sp.diff(u,z)
R=lambda sg:sp.diff(F(y),y,2)+(sg*sp.tanh(y)-lam*sp.cosh(y))*sp.diff(F(y),y)
num=lambda e:sp.N(e.subs({F:sp.Lambda(y,sp.sin(y)*sp.exp(y/3))}).doit().subs({y:sp.Rational(3,10)+I/5,lam:sp.Rational(7,5)}),30)
v=F(sp.asinh(z)); L2=w*sp.diff(v,z,2)-lam*w*sp.diff(v,z); z0=sp.sinh(sp.Rational(3,10)+I/5)
numz=lambda e:sp.N(e.subs({F:sp.Lambda(y,sp.sin(y)*sp.exp(y/3))}).doit().subs({z:z0,lam:sp.Rational(7,5)}),30)
print("operators in y:",abs(num(R(1))-numz(L))<1e-25,abs(num(R(-1))-numz(L2))<1e-25)
# (3)
def rr(s,n):
    d=lambda i:2*s-n+i; e=s*(s+1-n)
    return (e*(s-n)*(s-1)/(d(-2)*d(-1)*d(0)*d(1)),n*(n-2)*e/(d(-2)*d(0)*d(1)*d(2)),-2*e*(e+n*n-2*n)/(d(-1)*d(0)*d(2)*d(3)),
            n*(n-2)*e/(d(0)*d(1)*d(2)*d(4)),e*(s+1)*(s+2-n)/(d(1)*d(2)*d(3)*d(4)))
def g(v,n,M):
    C={0:Fr(1)}; out=[Fr(1)]
    for m in range(1,M+1):
        N={}
        for j,a in C.items():
            for i,r in zip(range(-2,3),rr(n*v+j,n)): N[j+i]=N.get(j+i,0)+r*a
        C={j:a/(2*n*m-j*(j+2*n*v+1-n)) for j,a in N.items()}; out.append(sum(C.values()))
    return out
random.seed(1); bad=0
for _ in range(20):
    nn=Fr(random.randint(10**5,3*10**6),1000003); v=Fr(random.randint(-10**7,10**7),1000033)
    bad+=g(v,nn,4)!=g(1-1/nn-v,nn,4)
print("g_v = g_{1-1/n-v}: failures",bad,"of 20 (through lambda^8)")
print("limits of r_j:",[sp.limit(e,s,sp.oo) for e in rr(s,n)])
