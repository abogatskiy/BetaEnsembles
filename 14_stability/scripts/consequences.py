"""Corollary 3 for random sites in the plane, m=7, N=3 (sites near the 7th roots of unity or Gaussian).
(a) minimum of |E prod h(x_i)|/E prod|h(x_i)| over h with arguments in [0,pi-0.3] (positive for beta<=2);
(c) N times the spectral gap of the chain that resamples one particle (at least 1 for beta<=2);
(d) the largest mass that no coupling with {y} in {x} can transport, with the weight |x-a|^beta w and with w (0 for beta<=2)."""
import numpy as np
from itertools import combinations as C
from scipy.optimize import linprog,minimize
from scipy.sparse import coo_matrix
m,N=7,3; S=list(C(range(m),N)); T=list(C(range(m),N-1)); iT={t:i for i,t in enumerate(T)}; A=np.array(S)
E=[(i,iT[tuple(j for j in s if j!=k)]) for i,s in enumerate(S) for k in s]
D=np.zeros((len(S),len(T)))
for i,j in E: D[i,j]=1
M=coo_matrix((np.ones(2*len(E)),([e[0] for e in E]+[len(S)+e[1] for e in E],list(range(len(E)))*2)),shape=(len(S)+len(T),len(E))).tocsr()
def law(x,w,b,L):
    p=np.array([np.prod(w[list(s)])*np.prod([abs(x[i]-x[j])**b for i,j in C(s,2)]) for s in L]); return p/p.sum()
lost=lambda p,q: 1+linprog(-np.ones(len(E)),A_ub=M,b_ub=np.r_[p,q],method='highs').fun
for b in (.5,1.,1.7,2.,3.,5.):
    R=np.random.default_rng(8); gap=low=9.; l1=l2=0.
    for t in range(150):
        near=t%2==0; x=np.exp(2j*np.pi*np.arange(m)/m)*(1+.1*R.normal(size=m)) if near else R.normal(size=m)+1j*R.normal(size=m); w=np.exp(R.normal(size=m)*(.3 if near else 1))
        a=R.normal()+1j*R.normal() if t%3 else x[0]*1.001; p=law(x,w,b,S)
        l1=max(l1,lost(p,law(x,w*abs(x-a)**b,b,T))); l2=max(l2,lost(p,law(x,w,b,T)))
        r=p@D/N; K=(D/N)@((D*p[:,None]).T/(N*r)[:,None]); h=np.sqrt(p); gap=min(gap,N*(1-np.sort(np.linalg.eigvalsh(h[:,None]*K/h))[-2]))
        if t<30:
            def f(v): h=np.exp(5*np.tanh(v[:m])+1j*(np.pi-.3)*(.5+.5*np.sin(v[m:]))); u=p*np.prod(h[A],1); return abs(u.sum())/abs(u).sum()
            low=min(low,min(minimize(f,R.normal(size=2*m),method='BFGS',options=dict(maxiter=150)).fun for _ in range(3)))
    print(f'beta={b}: (a) {low:.1e}  (c) {gap:.4f}  (d) {l1:.1e} {l2:.1e}',flush=True)
