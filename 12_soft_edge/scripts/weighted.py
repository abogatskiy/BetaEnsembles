"""Appendix A.3, s=1. (1) h=1F1(-alpha;1/2;-y^2), y=(n sqrt x)^{1/2}(r+sqrt x): h>0 and h_x+h_rr/n+(x-r^2)h_r+2 alpha r h=(2 alpha sqrt x+O(x^{-1/4}))h.
(2) Solutions with different data at Re t=T become proportional, also for complex t; v/h is nearly constant in z and does not vanish.
(3) The limit of v(z,t)/v(0,t) is analytic in t (Cauchy-Riemann equations)."""
import numpy as np
from scipy.special import hyp1f1
from scipy.sparse import diags, csc_matrix
from scipy.sparse.linalg import splu
def k(a,y): return np.exp(-y*y)*hyp1f1(.5+a,.5,y*y) if abs(y)<20 else hyp1f1(-a,.5,-y*y)
k=np.vectorize(k)
def h(a,n,r,x): return k(a,np.sqrt(n*np.sqrt(x))*(r+np.sqrt(x)))
for a,n in ((-.4,.5),(.3,1.),(1.3,.35)):
    out=[]
    for x in (1e2,1e3,1e4):
        w=x**-.25/np.sqrt(n); r=np.concatenate([-np.sqrt(x)+w*np.linspace(-6,6,241),np.sqrt(x)*np.linspace(-3,3,121)]); e=w*2e-3; d=x**-.5*1e-2
        H=h(a,n,r,x); hr=(h(a,n,r+e,x)-h(a,n,r-e,x))/(2*e); hrr=(h(a,n,r+e,x)-2*H+h(a,n,r-e,x))/e**2; hx=(h(a,n,r,x+d)-h(a,n,r,x-d))/(2*d)
        assert H.min()>0; out.append(abs((hx+hrr/n+(x-r*r)*hr)/H+2*a*r-2*a*np.sqrt(x)).max()*x**.25)
    print("alpha=%4.1f n=%.2f: x^{1/4} max|error| at x=1e2,1e3,1e4:"%(a,n),["%.2f"%o for o in out])
M=1600; ph=(np.arange(M)+.5)*2*np.pi/M; dp=2*np.pi/M; I=np.arange(M); S=lambda d:csc_matrix((np.ones(M),(I,(I+d)%M)),shape=(M,M))
D1=(8*(S(1)-S(-1))-(S(2)-S(-2)))/(12*dp); D2=(16*(S(1)+S(-1))-(S(2)+S(-2))-30*S(0))/(12*dp**2)
def solve(a,n,g,t1,T,eta,c=2.,N=1500):                                  # v=(1+z^2)^alpha g, z=c cot(phi/2), Crank-Nicolson from Re t=T to t1
    z=c/np.tan(ph/2); f=-2*np.sin(ph/2)**2/c; fp=-np.sin(ph)/c; q=1+z*z; dt=(T-t1)/N; g=g.astype(complex)
    def A(t): return diags(f*f/n)@D2+diags(f*fp/n+(t-z*z+4*a*z/(n*q))*f)@D1+diags(2*a*(1+(2*a-1)*z*z)/(n*q*q)+2*a*z*(t+1)/q)
    for j in range(N):
        B=A(T-(j+.5)*dt+1j*eta); g=splu(csc_matrix(S(0)-dt/2*B)).solve(g+dt/2*(B@g)); g/=abs(g).max()
    return z,g
z=2/np.tan(ph/2); i0=np.argmin(abs(z))
for a,n in ((-.4,.5),(.3,1.),(1.3,1.)):
    T=9.; hT=h(a,n,z,T)/(1+z*z)**a; one=np.ones(M)*(1+.5*np.cos(ph))
    for eta in (0.,1.5):
        r=[]
        for t1 in (7.,5.,3.):
            g1=solve(a,n,hT,t1,T,eta)[1]; g2=solve(a,n,one,t1,T,eta)[1]; r.append(abs(g1/g1[i0]-g2/g2[i0]).max()/abs(g1/g1[i0]).max())
        F=g1=solve(a,n,hT,5.,T,eta)[1]/(h(a,n,z,5.)/(1+z*z)**a); print("alpha=%4.1f n=%.1f Im t=%.1f: distance of the two directions at Re t=7,5,3:"%(a,n,eta),["%.0e"%x for x in r]," min|v/h|/max at 5: %.2f"%(abs(F).min()/abs(F).max()))
    e=.05; m=lambda t,eta:(lambda g:g/g[i0])(solve(a,n,hT,t,T+t-3,eta)[1])       # T=t+L
    dt=(m(3+e,1.)-m(3-e,1.))/(2*e); de=(m(3.,1+e)-m(3.,1-e))/(2*e); print("   |m_t + i m_eta|/|m_t| = %.0e"%(abs(dt+1j*de).max()/abs(dt).max()))
