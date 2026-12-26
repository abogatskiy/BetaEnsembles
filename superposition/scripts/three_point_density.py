"""Joint density D(y1,y2,y3) of the kept points for m=3, N=3 at six triples y, by scrambled Sobol integration over the 6 unkept points
(two per gap; the integrand is bounded), divided by prod |y_i-y_j|^4.  The theorem says that the ratio is constant for |B|=M in {2,3,4}.
Controls: M=5 and M=1; beta_B=4/3+1/4 at M=3.  This tests the full three-point law, which arc counts do not determine."""
import numpy as np, itertools
from scipy.stats import qmc
Y=np.array([[0,2.1,4.2],[0,1.,3.],[0,.7,1.5],[0,1.5,3.2],[0,.5,3.4],[0,2.5,3.1]]); R=8; n=9
pr=list(itertools.combinations(range(n),2)); cases={'M=3':(3,4/3),'M=2':(2,4/3),'M=4':(4,4/3),'M=1 (control)':(1,4/3),'M=5 (control)':(5,4/3),'M=3, beta_B+1/4 (control)':(3,4/3+.25)}
sub={M:list(itertools.combinations(range(n),M)) for M in range(1,6)}; idx={q:i for i,q in enumerate(pr)}
out={c:np.zeros((R,len(Y))) for c in cases}
for r in range(R):
    u=qmc.Sobol(6,seed=r).random_base2(14)
    for iy,y in enumerate(Y):
        e=np.append(y,2*np.pi); g=np.diff(e); z=np.concatenate([np.tile(y,(len(u),1)),e[:3].repeat(2)+u*g.repeat(2)],axis=1)
        L=np.log(np.abs(2*np.sin((z[:,[i for i,j in pr]]-z[:,[j for i,j in pr]])/2))); w=np.prod(g**2)/np.prod([abs(2*np.sin((y[i]-y[j])/2))**4 for i,j in((0,1),(0,2),(1,2))])
        for c,(M,bB) in cases.items():
            W=np.zeros((len(pr),len(sub[M])))
            for k,s in enumerate(sub[M]):
                t=np.isin(np.arange(n),s)
                for i,(a,b) in enumerate(pr): W[i,k]=bB if t[a] and t[b] else 2/3 if not(t[a] or t[b]) else 0
            out[c][r,iy]=w*np.exp(L@W).sum(1).mean()
for c,o in out.items():
    o=o/o.mean(); print(f'{c:28s} ratio:',' '.join(f'{a:.5f}+-{b:.5f}' for a,b in zip(o.mean(0),o.std(0,ddof=1)/R**.5)))
