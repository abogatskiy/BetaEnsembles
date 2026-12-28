"""Jacobi beta-ensemble on (-2,2), density prod(2-x)^a(2+x)^b|Delta|^beta; X = number of points 2cos(t) with t<theta.
(1) law of X from the walk of Section 4 (independent alpha_k, w->e^{i theta}(w-alpha)/(1-alpha w)) against direct integration of the density by weighted sampling.
(2) zeros of E s^X, exactly from the density: beta=2, N<=4, beta=4,6, N<=3, integer a,b, several theta (Sturm chains)."""
import numpy as np, itertools
from math import comb,pi,cos
from fractions import Fraction as Q
from collections import defaultdict
rng=np.random.default_rng(1)
def walk(n,beta,a,b,th,M):
    eta=np.full(M,th)                                                                  # lifted phase of w
    for k in range(2*n-1):
        p,q=((2*n-k-2)/4*beta+a+1,(2*n-k-2)/4*beta+b+1) if k%2==0 else ((2*n-k-3)/4*beta+a+b+2,(2*n-k-1)/4*beta)
        g,h=rng.gamma(p,size=M),rng.gamma(q,size=M)                                      # (1-alpha)/2=g/(g+h): density (1-x)^{p-1}(1+x)^{q-1}
        m=np.floor(eta/(2*pi)); f=eta-2*pi*m; f=2*np.arctan2(np.sin(f/2)*h,np.cos(f/2)*g)  # cot(f/2) -> cot(f/2)*g/h, fixes 0 and pi
        eta=2*pi*m+f+th
    # the last step is alpha=-1: zeros at w=-1; the rotation of the last step is already included
    return np.bincount(np.floor((eta/pi+1)/2).astype(int),minlength=n+1)/M
def direct(n,beta,a,b,th,M):
    x=4*rng.random((M,n))-2; w=np.prod((2-x)**a*(2+x)**b,axis=1)
    for i,j in itertools.combinations(range(n),2): w=w*abs(x[:,i]-x[:,j])**beta
    return np.bincount((x>2*cos(th)).sum(1),w,minlength=n+1)/w.sum()
def mom(a,b,E,K):                                                                       # y=(2+x)/4 in (0,1), y^b(1-y)^a, integer a,b: moments below and above E
    lo=[sum(Q((-1)**i*comb(a,i))*E**(b+k+i+1)/(b+k+i+1) for i in range(a+1)) for k in range(K)]
    al=[sum(Q((-1)**i*comb(a,i),b+k+i+1) for i in range(a+1)) for k in range(K)]
    return lo,[u-v for u,v in zip(al,lo)]
def pm(p,q):
    o=[Q(0)]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q): o[i+j]+=x*y
    return o
def poly(n,beta,a,b,E):
    lo,hi=mom(a,b,E,beta*(n-1)+1); P={(0,)*n:1}
    for i,j in itertools.combinations(range(n),2):
        for _ in range(beta):
            o=defaultdict(int)
            for k,v in P.items(): l=list(k); l[i]+=1; o[tuple(l)]+=v; l[i]-=1; l[j]+=1; o[tuple(l)]-=v
            P={k:v for k,v in o.items() if v}
    S=defaultdict(int)
    for k,v in P.items(): S[tuple(sorted(k))]+=v
    r=[Q(0)]*(n+1)
    for k,v in S.items():
        if v:
            t=[Q(v)]
            for e in k: t=pm(t,[lo[e],hi[e]])
            r=[x+y for x,y in zip(r,t)]
    return r
def sturm_real(p):                                                                      # number of distinct real zeros = degree, exactly
    def rem(f,g):
        f=f[:]
        while len(f)>=len(g):
            c=f[-1]/g[-1]
            for i in range(len(g)): f[len(f)-len(g)+i]-=c*g[i]
            f.pop()
        while f and f[-1]==0: f.pop()
        return f
    s=[p,[i*c for i,c in enumerate(p)][1:]]
    while True:
        r=rem(s[-2],s[-1])
        if not r: break
        s.append([-c for c in r])
    v=lambda L:sum(x*y<0 for x,y in zip(L,L[1:]))
    return v([f[-1]*(-1)**(len(f)-1) for f in s])-v([f[-1] for f in s])==len(p)-1
if __name__=="__main__":
    for n,beta,a,b,th in ((1,1.,.3,-.4,1.),(2,1.5,.5,-.3,1.3),(2,.6,0,0,.8),(3,1.7,0,1.2,1.6),(3,3.,.4,.2,1.9)):
        u,v=walk(n,beta,a,b,th,4000000),direct(n,beta,a,b,th,4000000); print(f"N={n} beta={beta} a={a} b={b}: walk {np.round(u,4)} density {np.round(v,4)} max diff {abs(u-v).max():.1e}",flush=True)
    ok=[]
    for n,beta in ((2,2),(3,2),(4,2),(2,4),(3,4),(2,6),(3,6)):
        for a,b in ((0,0),(2,0),(1,3)):
            for E in (Q(1,10),Q(1,3),Q(1,2),Q(4,5)): ok.append(sturm_real(poly(n,beta,a,b,E)))
    print(f"exact (Sturm): only real zeros in {sum(ok)}/{len(ok)} cases, beta=2,4,6")
