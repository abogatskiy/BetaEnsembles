"""One step of the phase recursion of the circular beta-ensemble (Killip-Stoiciu) and the half-line counts of Laguerre.
(1) law of X from the recursion with the kernel K_c against exact values; (2) K_c against random Moebius maps;
(3) spectral form of K_c; (4) Laguerre beta-ensemble, points below x: Riccati steps against N=2 quadrature, zeros."""
import numpy as np, mpmath as mp
from scipy.special import gammaln, loggamma, hyp2f1
from scipy.stats import gamma as Ga
t,w=np.polynomial.legendre.leggauss(400)
def profile(om,nu):                       # int dv (2cosh v-2cos om)^(-nu)
    return np.exp(2*gammaln(nu)-gammaln(2*nu))*np.sin(om/2)**(1-2*nu)*hyp2f1(.5,.5,nu+.5,np.cos(om/2)**2)
def K(c,f,g):                             # density in g=phi' given f=phi on (0,pi), unnormalized
    return (np.sin(f)*np.sin(g))**(c+1)*profile(f+g,c+1)/np.sin(g)**2
def law(N,beta,th,M=60):
    """phase a in cells of width 2pi; density on a in (0,2pi)+2pi m, nodes in phi=a/2"""
    x,wt=np.polynomial.legendre.leggauss(M); f=(x+1)*np.pi/2; wt=wt*np.pi/2; h=th/2
    # first step from the point phi=h, then shift by h (interpolated through re-evaluation of the kernel at shifted nodes)
    c=beta/2; norm=lambda c:1/(wt@K(c,np.array([[1.]]),f[:,None])[:,0])
    if N==1: return np.array([1-th/2/np.pi,th/2/np.pi])
    # piecewise nodes: cell split at h and pi-h so that the shifted density is smooth on pieces
    def nodes():                                            # panels graded towards 0, h, pi, where the kernel is concentrated
        g=.25**np.arange(12,0,-1)*2; e=[]
        for a,b in ((0,h),(h,np.pi)): m=(b-a)/2; e+=[np.concatenate([[a],a+m*g*.5,[a+m],(b-m*g*.5)[::-1],[b]])]
        F=[];W=[]; y,v=np.polynomial.legendre.leggauss(20)
        for E in e:
            for a,b in zip(E,E[1:]): F.append((y+1)/2*(b-a)+a);W.append(v/2*(b-a))
        return np.concatenate(F),np.concatenate(W)
    F,W=nodes(); back=np.where(F>h,F-h,F-h+np.pi); wrap=F<h     # F = value after the shift, back = before
    d=np.zeros((N+1,len(F))); d[0]=norm(c)*K(c,np.array(h),back); 
    d[1,wrap]=d[0,wrap]; d[0,wrap]=0
    for k in range(1,N-1):
        c=beta*(k+1)/2; T=norm(c)*K(c,F[None],back[:,None]); e=(d*W)@T.T; g=np.zeros_like(e); g[:,~wrap]=e[:,~wrap]; g[1:,wrap]=e[:-1,wrap]; d=g
    p=np.zeros(N+1); fr=F/np.pi
    for m in range(N+1):
        p[m]+=(d[m]*W)@(1-fr)
        if m<N: p[m+1]+=(d[m]*W)@fr
    return p
if __name__=="__main__":
    exec(open('arc_zeros.py').read().split("for N,k in ((3,2)")[0]); 
    for N,k in ((2,2),(3,2),(4,2),(4,3)):
        S=poly_even(N,k)
        for f in (.13,.4):
            e=np.array([float(v) for v in gen_even(S,N,2*mp.pi*f)]); p=law(N,2*k,2*np.pi*f); print(f"(1) beta={2*k} N={N} arc {f}: max difference from exact {abs(p-e/e.sum()).max():.1e}, sum-1 {p.sum()-1:.0e}")
    rng=np.random.default_rng(1); n=1000000
    for c,f0 in ((.4,.7),(2.3,2.)):
        g=np.sqrt(1-rng.random(n)**(1/c))*np.exp(2j*np.pi*rng.random(n)); M=lambda z:(z-g)/(1-g.conj()*z)
        a=np.angle(M(np.exp(2j*f0))/M(1.))%(2*np.pi)/2; u=(t+1)/2; x,wt=np.pi*(u**8/(u**8+(1-u)**8)),0; wt=w/2*np.pi*8*(u*(1-u))**7/(u**8+(1-u)**8)**2; k=K(c,np.array(f0),x); k/=wt@k
        for q in (np.cos,np.sin,lambda y:np.cos(2*y)): print(f"(2) c={c}: moments {q(a).mean():.4f} {wt@(k*q(x)):.4f}")
    for nu in (.7,2.5):
        s=np.linspace(-60,60,24001); H=np.exp(2*loggamma(nu/2+1j*s/2).real-gammaln(nu)*1)     # FT of (2cosh)^-nu up to a constant
        X=np.array([-2.,-.5,.8,2.4]); A=(np.exp(np.outer(X,s))@(H**2)); B=profile(X+np.pi,nu); print(f"(3) nu={nu}: ratio to spectral form constant:",np.round(B/A/(B/A)[0],10))
    def lag(N,beta,a,x0,M=500,q=60):
        """B bidiagonal, diagonal^2 q_k~Gamma(beta(N-k)/2+a'), e_k~Gamma(beta(N-k-1)/2): density prod l^(a'-1+...)e^-l; pivots d=q+s, s'=e s/d-x0"""
        qs=lambda k:beta*(N-1-k)/2+a+1; es=lambda k:beta*(N-1-k)/2
        rng=np.random.default_rng(5); n=1000000; s=-x0*np.ones(n); X=np.zeros(n,int)
        for k in range(N):
            d=rng.gamma(qs(k),size=n)+s; X+=d<0
            if k<N-1: s=rng.gamma(es(k),size=n)*s/d-x0
        return np.bincount(X,minlength=N+1)/n
    for beta,a,x0 in ((1.5,.3,2.),(3,0.,4.)):
        x,wt=np.polynomial.laguerre.laggauss(80)
        g=np.linspace(0,60,6001)[1:]-.005; D=np.abs(g[:,None]-g[None])**beta*np.outer((g**a*np.exp(-g)),(g**a*np.exp(-g))); b=g<x0
        e=np.array([D[~b][:,~b].sum(),2*D[b][:,~b].sum(),D[b][:,b].sum()]); print(f"(4) Laguerre beta={beta} N=2:",np.round(lag(2,beta,a,x0),4),np.round(e/e.sum(),4))
    for beta in (.7,3): p=lag(4,beta,.2,5.); print(f"(4) beta={beta} N=4 zeros",np.round(np.roots(p[::-1]),3))
