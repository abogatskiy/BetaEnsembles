"""One-particle functions (Section 1.3): for a random set A of sites and a site x outside it, the partial fractions of
E[s^X 1_x]/E[s^X] = sum_j rho_j(x)/(1+(s-1)q_j) have rho_j(x)>=0, and sum_{x outside A} rho_j(x) = 1-q_j. Sites in the plane."""
import numpy as np
from itertools import combinations as C
R=np.random.default_rng(6)
for b in (.5,1.,1.7,2.,3.):
    neg=nr=n=0; err=0.
    for _ in range(1500):
        m,N=8,R.integers(2,5); x=R.normal(size=m)+1j*R.normal(size=m); w=np.exp(R.normal(size=m)); A=np.array(list(C(range(m),N))); k=np.prod(w[A],axis=1)
        for i,j in C(range(N),2): k=k*abs(x[A[:,i]]-x[A[:,j]])**b
        k/=k.sum(); X=(A<4).sum(1); p=np.bincount(X,k,N+1); z=np.roots(p[::-1]); dp=np.polyder(p[::-1])   # A = sites 0..3; N<=4, so all p_k>0
        if abs(z.imag).max()>1e-7*abs(z).max(): nr+=1; continue
        z=z.real; q=1/(1-z); gap=min([abs(u-v)/(abs(u)+abs(v)) for u,v in C(z,2)]+[1])
        if gap<1e-3: continue
        n+=1; tot=0.
        for y in range(4,m):
            f=np.bincount(X,k*(A==y).any(1),N+1); r=np.polyval(f[::-1],z)/np.polyval(dp,z)*q; neg+=(r<-1e-7).any(); tot=tot+r
        err=max(err,abs(tot-(1-q)).max())
    print(f'beta={b}: {n} cases, nonreal zeros {nr}, negative rho_j: {neg}, max |sum rho_j-(1-q_j)| {err:.1e}')
