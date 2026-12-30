"""Extremal zeros of P_N in the sector 0<=arg z<=pi-s (Section 3). Fixed planar sites, beta>2, where zeros exist.
Maximize s over moduli r and splittings of the sites into arg=0 (group 1) and arg=pi-s (group 2). At the maximum check:
z_a P_a = c y_a with y real, y>0 on group 1, y<0 on group 2; S=-Im(W/c), W_ab=z_a z_b P_ab: row sums 0, exactly one positive eigenvalue;
-int S(phi,phibar) d^2z = 4 pi sum_{a<b} S_ab ln|x_a-x_b| >= -int |S(phi,phi)| d^2z; Im(dP/dbeta /c) = -sum_{a<b} S_ab ln|x_a-x_b|."""
import numpy as np
from itertools import combinations as C
from scipy.optimize import minimize
R=np.random.default_rng(2)
def tab(x,N,b):
    A=np.array(list(C(range(len(x)),N))); D=np.abs(x[:,None]-x)+np.eye(len(x)); k=np.ones(len(A)); lg=np.zeros(len(A))
    for i,j in C(range(N),2): k*=D[A[:,i],A[:,j]]**b; lg+=np.log(D[A[:,i],A[:,j]])
    return A,k,lg
for N,m,b in ((2,4,2.6),(2,4,4.),(3,6,4.),(3,6,6.),(4,8,6.)):
    x=np.exp(2j*np.pi*np.arange(m)/m)*(1+.1*R.normal(size=m)+.1j*R.normal(size=m)); A,k,lg=tab(x,N,b); best=None
    for tr in range(24):
        g=np.arange(m)%2 if tr<12 else R.integers(0,2,m)
        if g.sum() in (0,m): continue
        cnt=g[A].sum(1)
        def ang(t,full=False,cnt=cnt):
            t=np.clip(t-t.mean(),-20,20); c=np.bincount(cnt,k*np.exp(t[A].sum(1)),N+1); z=np.roots(np.trim_zeros(c[::-1])); z=z[z.imag>1e-12]
            if len(z)==0: return 0.
            q=z[np.argmin(np.angle(z))]; return q if full else np.angle(q)-np.pi
        st=min((R.normal(size=m)*R.uniform(0,2) for _ in range(300)),key=ang)
        if ang(st)==0: continue
        o=minimize(ang,st,method='Nelder-Mead',options=dict(maxiter=6000,maxfev=6000,adaptive=True)); 
        if abs(o.x).max()<15 and (best is None or o.fun<best[0]): best=(o.fun,o.x,g,ang)
    if best is None: print(N,m,b,'no zero found'); continue
    f,t,g,ang=best; o=minimize(ang,t,method='BFGS',options=dict(gtol=1e-10)); t=o.x if o.fun<=f else t; q=ang(t,True)
    z=np.exp(t)*np.where(g==1,q,1); w=k*np.prod(z[A],axis=1); I=np.zeros((len(A),m)); np.put_along_axis(I,A,1,1)
    t=t-t.mean(); y=I.T@w; c=y[g==0].sum(); c/=abs(c); y=y/c; W=I.T@(w[:,None]*I); np.fill_diagonal(W,0); S=-(W/c).imag; nS=abs(S).sum()
    L=np.log(abs(x[:,None]-x)+np.eye(m)); e=np.linalg.eigvalsh(S)
    n=700; r=(np.arange(n)+.5)/n; th=2*np.pi*np.arange(n)/n; Z=(r[:,None]*np.exp(1j*th)).ravel(); J=np.abs(Z); ar=ab=0
    for zz,wt in ((Z,J),(1/Z,J**-3)):
        for i in np.array_split(np.arange(len(Z)),20):
            p=1/(zz[i,None]-x); u=p@S; ar+=-((u*p.conj()).sum(1).real*wt[i]).sum(); ab+=(abs((u*p).sum(1))*wt[i]).sum()
    d=2*np.pi/n/n; print(f'N={N} m={m} beta={b}: s={np.pi-np.angle(q):.4f} |P|/sum|w| {abs(w.sum())/abs(w).sum():.0e}; Im y/|y| {abs(y.imag).max()/abs(y).max():.0e}; signs ok {bool(np.all(y.real*(1-2*g)>0))}; rows {abs(S.sum(1)).max()/nS:.0e}; eig>0: {(e>1e-6*abs(e).max()).sum()}; -int S(phi,phibar) {ar*d/nS:.5f} = {4*np.pi*(S*L).sum()/2/nS:.5f} >= {-ab*d/nS:.5f}; dP/dbeta check {abs((w@lg/c).imag+(S*L).sum()/2)/nS:.0e}',flush=True)
