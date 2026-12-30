"""Two disjoint sets (Section 1.3). q^1,q^2,q^12: Bernoulli parameters of X1,X2,X1+X2, h = binary entropy.
Tests for random sites on the line, weights, sets: I(X1;X2) <= sum h(q^1)+sum h(q^2)-sum h(q^12), and the majorization
sum of r largest q^12 <= sum of r largest q^1 + sum of r largest q^2."""
import numpy as np
from itertools import combinations as C
R=np.random.default_rng(4); h=lambda q:-sum(t*np.log(t) for t in np.r_[q,1-q] if t>1e-14)
def par(p):                                              # p_k=P(X=k) -> parameters; None if zeros are not real
    p=np.trim_zeros(np.where(p<1e-14,0,p),'b'); z=np.roots(p[::-1])
    if len(z) and abs(z.imag).max()>1e-5*(1+abs(z).max()): return None
    return np.sort(1/(1-z.real))[::-1]
for b in (.5,1.,1.7,2.,3.):
    bad=maj=nr=n=0; rat=[]
    for _ in range(4000):
        m=8; N=R.integers(2,5); x=np.sort(R.normal(size=m)); w=np.exp(1.5*R.normal(size=m)); A=np.array(list(C(range(m),N))); k=np.prod(w[A],axis=1)
        for i,j in C(range(N),2): k=k*abs(x[A[:,i]]-x[A[:,j]])**b
        k/=k.sum(); g=R.integers(0,3,m); J=np.zeros((N+1,N+1)); np.add.at(J,((g[A]==1).sum(1),(g[A]==2).sum(1)),k)
        a,c=J.sum(1),J.sum(0); s=np.array([sum(J[i,t-i] for i in range(t+1)) for t in range(N+1)]); q=[par(a),par(c),par(s)]
        if any(t is None for t in q): nr+=1; continue
        P=np.outer(a,c); M=J>1e-15; I=(J[M]*np.log(J[M]/P[M])).sum(); B=h(q[0])+h(q[1])-h(q[2]); n+=1; bad+=I>B+1e-6
        if B>1e-3: rat.append(I/B)
        f=[np.cumsum(np.r_[t,np.zeros(N-len(t))]) for t in q]; maj+=np.any(f[2]>f[0]+f[1]+1e-5)
    print(f'beta={b}: tested {n}, nonreal {nr}; I>bound: {bad}; majorization fails: {maj}; median, max I/bound {np.median(rat):.2f}, {max(rat):.2f}')
