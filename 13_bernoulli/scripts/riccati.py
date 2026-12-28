"""Zeros of E[s^X], X = number of negative terms of the Riccati (Sturm) sequence r_1=a_1, r_{k+1}=a_{k+1}-b_k^2/r_k,
i.e. number of eigenvalues below 0 of a random Jacobi matrix with independent entries.
Prediction: real negative zeros if a_k has a Polya frequency density and b_k is constant or a chi variable.
Controls: densities of a_k which are not log-concave (bimodal), or log-concave but not Polya frequency (uniform).
Mass is conserved: K[i,j]=P(r' in cell i | r=node j) from the distribution function. Each case at two resolutions."""
import numpy as np
from scipy.special import ndtr
from scipy.special import roots_genlaguerre
def grid(M):
    e=np.linspace(-np.pi/2,np.pi/2,2*M+1); e[M]=0; r=np.tan((e[1:]+e[:-1])/2); R=np.tan(e); R[0]=-np.inf;R[-1]=np.inf;R[M]=0
    return r,R
def run(N,cdf,ker,M):
    r,R=grid(M); neg=r<0; g=np.zeros((N+1,2*M)); d=np.diff(cdf(R)); g[1,neg]=d[neg]; g[0,~neg]=d[~neg]
    for k in range(1,N):
        h=g@ker(k,r,R).T; g=np.zeros_like(h); g[:,~neg]=h[:,~neg]; g[1:,neg]=h[:-1,neg]
    return g.sum(1)
def const(cdf):
    c={}
    def ker(k,r,R):
        if len(r) not in c: c[len(r)]=np.diff(cdf(R[:,None]+1/r[None]),axis=0)
        return c[len(r)]
    return ker
def chi(cdf,beta,q=40):
    def ker(k,r,R):
        x,w=roots_genlaguerre(q,beta*k/2-1); w=w/w.sum()
        return sum(wi*np.diff(cdf(R[:,None]+2*xi/beta/r[None]),axis=0) for xi,wi in zip(x,w))
    return ker
def rep(tag,N,cdf,ker,Ms=(300,600)):
    o=[]
    for M in Ms:
        p=run(N,cdf,ker,M); z=np.roots(p[::-1]); z=z[abs(z)>0]; o.append((p,max(abs(z.imag)/abs(z)),z))
    print(f"{tag}: mass-1 {o[-1][0].sum()-1:.0e}, change with grid {abs(o[0][0]-o[1][0]).max():.0e}, max|Im|/|s| {o[0][1]:.1e} -> {o[1][1]:.1e}",flush=True)
G=lambda mu,sd:(lambda y: ndtr((y-mu)/sd))
if __name__=="__main__":
    N=8
    for sd in (.3,1,3):
        for E in (0,.7,2): c=G(-E,sd); rep(f"Anderson, Gaussian disorder sd={sd} E={E}",N,c,const(c))
    for w in (.5,1,2,4):
        c=lambda y,w=w: np.clip((y+w)/(2*w),0,1); rep(f"control: Anderson, uniform on [-{w},{w}], E=0",N,c,const(c))
    for d,sd in ((1.5,.3),(3,.4)):
        c=lambda y,d=d,sd=sd:(ndtr((y-d)/sd)+ndtr((y+d)/sd))/2; rep(f"control: bimodal +-{d}",N,c,const(c))
    for beta in (.6,1,2,3.3,7):
        for E in (0,1.): c=G(E,np.sqrt(2/beta)); rep(f"Gaussian beta={beta}, points above {E}, N=6",6,c,chi(c,beta))
