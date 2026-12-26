"""Numerical checks (python-flint ball arithmetic), irrational n.  M(c;x) = int P(u;x) e^{-2 pi i c u} du over Im u = y, with P from the series at x=0.
(1) h(x) = e^{i c sigma} sigma^{kappa c^2} M(c;x) against C(c)^2 (1+c_1/sigma+c_2/sigma^2), sigma = 2 pi x, for arg x = 0, pi/4, pi/2, 3pi/4:
    the error times |sigma|^3 stays bounded.  C(c)^2 is taken from the largest real x.
(2) g_u(lambda) -> exp(-lambda^2/16n) as u -> oo.
(3) gamma_u at u=1-l/n (n>3) and u=-l (n<1/3): the exponent of |gamma| at these points is 1 (simple zeros); "True" marks points right of u_0=(n-1)/2n.
(4) the formula for gamma_u/gamma_{u-1}.
The factors a_j, b_l, gamma_v and the coefficients of g_v do not depend on x and are computed once for each u."""
import sys, os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','09_small_x','scripts'))
from multiprocessing import Pool
from small_x import *
ctx.prec=220
NS={"1/sqrt2":1/arb(2).sqrt(),"sqrt3":arb(3).sqrt()}
RQ=[(r,q) for r in ("0.8","1.2","1.8") for q in range(4)]
XS=[acb(arb(r))*(I*PI*q/4).exp() for r,q in RQ]; CS=[acb("0.2"),acb("0.3","0.1")]
LO,HI,H=-3.2,6.0,14                      # range of Re u, step 1/H: trapezoidal rule, the integrand decays like a Gaussian
def node(a):
    """contribution of one node u to the integrals for all x and c"""
    nm,i=a; n=NS[nm]; u=acb(arb(LO)+arb(i)/H,arb("0.35")); vmax=HI+1.6-(LO+i/H); m=int(14+16.2*float(n)**.5)
    J=int(vmax)+1; L=int(vmax*float(n))+1; A=row(u,n,J,0); B=row(u,n,L,1); k=kappa(u,n)
    l2=[(PI*n*x)**2 for x in XS]; lx=[x.log() for x in XS]; tot=[acb(0)]*len(XS)
    for l in range(L+1):
        v=u+l/n; q=k
        for j in range(J+1):
            if j+l/float(n)<=vmax:
                g=block(v,n,m)[::-1]; f=A[j]*B[l]*q; ev=E(v,n)
                for r in range(len(XS)):
                    s=acb(0)
                    for co in g: s=s*l2[r]+co
                    tot[r]+=f*(ev*lx[r]).exp()*s
            q*=r1(v,n); v=v+1
        k*=rh(u+l/n,n)
    w=[(-2*PI*I*c*u).exp()/H for c in CS]
    return nm,[[[(p*z).real.str(45,radius=False),(p*z).imag.str(45,radius=False)] for z in w] for p in tot]   # strings: acb cannot be pickled
if __name__=="__main__":
    N=round((HI-LO)*H); T={nm:[[acb(0)]*2 for _ in XS] for nm in NS}
    with Pool(10) as pool:
        for nm,o in pool.imap_unordered(node,[(nm,i) for nm in NS for i in range(N+1)]):
            for r,z in enumerate(o):
                for a in (0,1): T[nm][r][a]+=acb(*z[a])
    for nm,n in NS.items():
        k=2/n; R=[]
        for x,z in zip(XS,T[nm]):
            s=2*PI*x; o=[]
            for c,M in zip(CS,z):
                c1=I*c**3*k**2; c2=-c**2*k*(2*c**4*k**3+5*c**2*k**2+k**2-4*k+4)/4
                o.append(complex((I*c*s).exp()*(k*c*c*s.log()).exp()*M/(1+c1/s+c2/s**2)))
            R.append(o)
        ref=R[RQ.index(("1.8",0))]
        for (r,q),o in zip(RQ,R):
            print("(1)",nm,"|x| =",r,"arg x = %d pi/4:"%q,"  ".join("ratio %.6f%+.6fi, |s|^3 err %.2f"%((d:=v/f).real,d.imag,abs(d-1)*(6.28318*float(r))**3) for v,f in zip(o,ref)))
    l2=acb(4)
    for nm,n in NS.items():
        f=lambda v: sum((g*l2**i for i,g in enumerate(block(acb(v,1),n,25))),acb(0))
        print("(2)",nm,["%.1e"%abs(complex(f(v)/(-l2/(16*n)).exp()-1)) for v in (10,100,1000)])
    for n in (arb(19).sqrt(),1/arb(19).sqrt()):
        u0=(n-1)/(2*n); z=[1-l/n for l in range(2,5)] if n>1 else [arb(-l) for l in range(1,4)]; d=arb("1e-20")
        print("(3) n = %.4f"%float(n),[("%.4f"%float(v),float(v)>float(u0),"%.2f"%float((abs(kappa(acb(v+10*d),n))/abs(kappa(acb(v+d),n))).log()/arb(10).log())) for v in z])
    for nm,n in NS.items():
        u=acb("0.7","0.4"); y=n*(u-1)
        f=((2*y+1)*(PI*n).log()).exp()*ga(y+n)*ga(y+2-n)*ga(y+1)**2/(ga(2*y+n+1)*ga(2*y+2-n)*(2*y+1)*(y*arb(4).log()).exp()*ga(y+arb("0.5"))**2)
        print("(4)",nm,"%.1e"%abs(complex(kappa(u,n)/kappa(u-1,n)/f-1)))
