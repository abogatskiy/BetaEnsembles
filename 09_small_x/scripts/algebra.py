"""Exact checks (symbolic in w=omega and T) of the operator identities.  Operators are finite sums f(T) S^k, S=s^{-1}: u->u+1,
S T = w T S;  L=(1-w T)S;  D=e^{i pi E_u}: D^{-1} S D = -T S.  hs = s+2T-TL, hT = T(1-L)^2 are the conjugates of s, T by e(L)^2.
Every line must print {} (zero operator)."""
import sympy as sp
w,T=sp.symbols('w T'); I1=sp.Integer(1)
cl=lambda a:{k:v for k,v in ((k,sp.factor(sp.together(v))) for k,v in a.items()) if v!=0}
def mul(a,b):
    r={}
    for i,f in a.items():
        for j,g in b.items(): r[i+j]=r.get(i+j,0)+f*sp.sympify(g).subs(T,w**i*T)
    return cl(r)
def add(*ts):
    r={}
    for c,a in ts:
        for k,v in a.items(): r[k]=r.get(k,0)+c*v
    return cl(r)
def prod(*a):
    r=a[0]
    for b in a[1:]: r=mul(r,b)
    return r
one={0:I1}; t0={0:T}; ti={0:1/T}; S={1:I1}; s={-1:I1}; L={1:1-w*T}
def conjD(a):
    A={1:-T}; Ai={-1:-w/T}; r={}
    for k,f in a.items():
        m=one
        for _ in range(abs(k)): m=mul(m,A if k>0 else Ai)
        r=add((1,r),(1,mul({0:f},m)))
    return r
oms=add((1,one),(-1,s)); Z=prod(oms,oms,t0); sp1=mul(S,add((1,one),(-1,Z)))
omL=add((1,one),(-1,L)); hT=prod(t0,omL,omL); hs=add((1,s),(2,t0),(-1,mul(t0,L)))
print("D^-1 s' D = hs:",add((1,conjD(sp1)),(-1,hs)))
q=add((1,one),(-1,hs))
print("w D^-1 Z D hT = (1-hs)^2:",add((w,mul(conjD(Z),hT)),(-1,mul(q,q))))
a=add((1,S),(-2,one),(1,s))
lhs=add((1,L),(-2,one),(2,hT),(1,mul(hs,add((1,one),(-1,hT)))))
print("covariance:",add((1,lhs),(1,prod(conjD(a),{0:1-T},hT))))
t=add((1,t0),(w,ti),(2,L),(-2,mul(ti,L)),(1/w,prod(ti,L,L)))
print("coefficients of H (variable t below):",t)
print("a(T^-1-1) = (w s H - H s)/(w^2-1) - s:",add((1,mul(a,{0:1/T-1})),(-w/(w**2-1),mul(s,t)),(1/(w**2-1),mul(t,s)),(1,s)))
c1=-2*(w-1)**2*(w+1)/w; c0=2*(w**2-1)**2/w
print("quadratic relation:",add((1,prod(t,t,s)),(-(w+1/w),prod(t,s,t)),(1,prod(s,t,t)),(w*(w-1/w)**2,s),(-c1,t),(-c0,one)))
print("a(1-T) f s^-1 = H-1-w:",add((1,prod(a,{0:1-T},{0:1/T-w},S)),(-1,t),(1+w,one)))
print("w^-1 T^-1 s^-1 (1-T) = w^-1 f s^-1:",add((1/w,prod(ti,S,{0:1-T})),(-1/w,mul({0:1/T-w},S))))
# psi''-psi' = sum_j r_j(sigma) psi_{sigma+j} for psi_sigma ~ sum_k (sigma)_k (n-1-sigma)_k (-1/t)^k/k!
from fractions import Fraction as F
def ps(g,n,K):
    c=[F(1)]
    for k in range(K): c.append(-c[-1]*(g+k)*(n-1-g+k)/(k+1))
    return c
def r(g,n):
    d=lambda i:2*g-n+i; e=g*(g+1-n)
    return {-2:e*(g-n)*(g-1)/(d(-2)*d(-1)*d(0)*d(1)),-1:n*(n-2)*e/(d(-2)*d(0)*d(1)*d(2)),0:-2*e*(e+n*n-2*n)/(d(-1)*d(0)*d(2)*d(3)),
     1:n*(n-2)*e/(d(0)*d(1)*d(2)*d(4)),2:e*(g+1)*(g+2-n)/(d(1)*d(2)*d(3)*d(4))}
bad=0
for g,n in ((F(3,7),F(5,11)),(F(-13,5),F(7,3)),(F(19,8),F(12,7))):
    K=14; c=ps(g,n,K); R=r(g,n); C={j:ps(g+j,n,K) for j in R}
    for k in range(K):
        l=(F(k-2)*(k-1)*c[k-2] if k>=2 else 0)+(F(k-1)*c[k-1] if k>=1 else 0)
        bad+= l!=sum(R[j]*C[j][k] for j in R)
print("contiguity, number of failures:",bad)
