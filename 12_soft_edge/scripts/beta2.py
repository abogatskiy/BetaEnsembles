"""beta=2 (n=1): reduction of the edge RH problem to Painleve XXXIV.
V_ww=(w^2-t+1/(w-q))V_w+(-p w+H+r/(w-q))V,  V_t=-(V_w+r V)/(w-q)-H V,  H=r^2+r(q^2-t)+p q.
1. symbolic: compatibility <=> q'=H_r, r'=-H_q;  u=-r solves u''=4u^2+2tu+(u'^2-p^2)/(2u), q''=2q^3-2tq-(1+2p).
2. numerical: L=(ln F)'=-H from the solver of the partial differential equation, u=-L', q=(p-u')/(2u): residual of -L=H."""
import sympy as sp, numpy as np
from multiprocessing import Pool
def symbolic():
    w,t,p=sp.symbols('w t p'); q=sp.Function('q')(t); r=sp.Function('r')(t); H=r**2+r*(q**2-t)+p*q
    P=w**2-t+1/(w-q); Q=-p*w+H+r/(w-q)
    A=sp.Matrix([[0,1],[Q,P]]); a=-1/(w-q); b=-r/(w-q)-H                        # d_w(V,V_w)=A(V,V_w); V_t=a V_w+b V
    B=sp.Matrix([[b,a],[sp.diff(b,w)+a*Q,sp.diff(a,w)+b+a*P]])
    ham={q.diff(t):sp.diff(H,r),r.diff(t):-sp.diff(H,q)}
    Z=(A.diff(t)-B.diff(w)+A*B-B*A).subs(ham); print("compatibility:",sp.simplify(Z))
    d=lambda f:sp.diff(f,t).subs(ham)
    print("Painleve II:",sp.simplify(d(d(q))-(2*q**3-2*t*q-1-2*p)))
    u=-r; print("Painleve XXXIV:",sp.simplify(d(d(u))-(4*u**2+2*t*u+(d(u)**2-p**2)/(2*u)))," (ln F)''+u:",sp.simplify(d(-H)+u))
a0,b0,M=-2.0,1.0,26
def job(c):
    from stokes_shift import solve
    s,p=c; x=np.cos(np.pi*(np.arange(M)+.5)/M); ts=[float(v) for v in (a0+b0)/2+(b0-a0)/2*x]
    K,g,L,out=solve(1.0,s,p,ts,K=120,h=0.01); return np.array([float(sum(out[t]).real) for t in ts]),x
if __name__=="__main__":
    symbolic(); C=np.polynomial.chebyshev; cases=[(0.3,0.6),(0.7,-0.4),(0.1,1.3),(0.4,0.0)]
    with Pool(4) as pool: res=pool.map(job,cases)
    for (s,p),(F,x) in zip(cases,res):
        c=C.chebfit(x,np.log(F),M-3); D=lambda k,y:C.chebval(y,C.chebder(c,k))*(2/(b0-a0))**k; y=np.array([-.6,-.1,.4]); t=(a0+b0)/2+(b0-a0)/2*y
        L,u,up=D(1,y),-D(2,y),-D(3,y)
        def f(p): q=(p-up)/(2*u); return -L-(u*u-u*(q*q-t)+p*q)
        print("s=%.1f p=%.1f  t=%s  u=%s  residual %s   with p+0.1: %s"%(s,p,np.round(t,2),np.round(u,6),["%.0e"%abs(v) for v in f(p)],["%.0e"%abs(v) for v in f(p+.1)]))
