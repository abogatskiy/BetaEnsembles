"""Appendix A. (1) Barriers exp(-Phi): the inequality Phi_tau <= Phi_x (d - Phi_x/n) + Phi_xx/n (+ const) in the three stages.
(2) Re(xi^3/3-xi) is monotone on the paths of Fig. 4.
(3) The probability not to be near sqrt(2T) at time 2T decreases like exp(-c T^{3/2}), uniformly in the position at time T."""
import numpy as np
np.seterr(invalid='ignore')                          # 0/0 where X has reached the zero of g; there both sides are 0
from scipy.sparse import diags, csc_matrix
from scipy.sparse.linalg import splu
rng=np.random.default_rng(1); c=.25
def flow(x,tau,G):                                   # X_tau = c g(X), X(x,0)=x, g=y^2-G
    q=np.sqrt(G); E=(x-q)/(x+q)*np.exp(2*q*c*tau); return q*(1+E)/(1-E)
worst=[np.inf]*3
for _ in range(400):
    n=rng.uniform(.2,4); K=10**rng.uniform(1.5,4); G=K+3; x0=1.1*np.sqrt(K)
    if x0**2-G<np.sqrt(64*x0/n): continue            # K>=K_0(n)
    x=x0*10**np.linspace(0,3,400); g=x*x-G
    for tau in -10**rng.uniform(-4,0,20):            # stage 1: Phi=Theta(X)/2
        X=flow(x,tau,G); gX=X*X-G; Fx=n*gX**2/g/2; Fxx=n*(gX/g)**2*(2*X-x); Ft=n*c*gX**2/2
        worst[0]=min(worst[0],((Fx*(g-Fx/n)+Fxx/n-Ft)/(n*gX**2)).min(initial=np.inf,where=gX>0))
        X=flow(x,tau,G); gX=X*X-G                    # stage 2 (tau>0, flow reversed): Phi=Theta(x)-Theta(X)/2
        wx=n*gX**2/g/2; Fx=n*g-wx; Fxx=2*n*x-n*(gX/g)**2*(2*X-x); Ft=n*c*gX**2/2
        worst[1]=min(worst[1],((Fx*(g-Fx/n)+Fxx/n-Ft)/(n*gX**2+x)).min())
    al=rng.uniform(-.5,2); mu0=-K; Cp=rng.uniform(0,20); A=2*(n+4*abs(al)+2)+4; y=K*10**np.linspace(0,3,400)+50
    for tau in rng.uniform(0,1,20):                  # stage 3: Phi=n(x^3/3+mu x)-A ln x-C'X, X=x/(1+c x tau), mu'=1
        mu=mu0+tau; k=1/(1+c*y*tau); X=y*k; wx=A/y+Cp*k*k; Fx=n*(y*y+mu)-wx; Fxx=2*n*y+A/y**2+2*c*tau*k**3*Cp
        d=y*y+mu+4*al/(n*y); worst[2]=min(worst[2],((Fx*(wx/n+4*al/(n*y))+Fxx/n-(n*y+c*Cp*X*X))/y).min())   # d-Phi_x/n written without cancellation
print("min of (right-left)/scale in stages 1,2,3:",["%.3f"%w for w in worst])
th=lambda z:(z**3/3-z); e=np.linspace(0,6,2000)
for s in (1,-1):
    f=th(s*np.sqrt(1+e*e/3)+1j*e); print("branch through %+d: |Im| <= %.0e, Re monotone:"%(s,abs(f.imag).max()),bool((s*np.diff(f.real)<0).all()))
def bad(T,n,M=1500,K=1200):                          # backward equation from 2T to T, z=sqrt(T)cot(phi/2), implicit finite differences
    ph=(np.arange(M)+.5)*2*np.pi/M; h=2*np.pi/M; z=np.sqrt(T)/np.tan(ph/2); f=2*np.sin(ph/2)**2/np.sqrt(T); fp=np.sin(ph)/np.sqrt(T)
    v=(abs(z-np.sqrt(2*T))>np.sqrt(2*T)/2).astype(float); i=np.arange(M); C=lambda d:csc_matrix((np.ones(M),(i,(i+d)%M)),shape=(M,M))
    D1=(C(1)-C(-1))/(2*h); D2=(C(1)-2*C(0)+C(-1))/h**2; dt=T/K
    for j in range(K):
        t=2*T-(j+.5)*dt; v=splu(csc_matrix(C(0)-dt*(diags(f*f/n)@D2+diags(f*fp/n-(t-z*z)*f)@D1))).solve(v)
    return v.max()
for n in (.5,1.): 
    r=[bad(T,n) for T in (2.,3.,4.)]; print("n=%.1f, T=2,3,4: sup P ="%n,["%.1e"%a for a in r]," -ln P/T^{3/2} =",["%.2f"%(-np.log(a)/T**1.5) for a,T in zip(r,(2,3,4))])
