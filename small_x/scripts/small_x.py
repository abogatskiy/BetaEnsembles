"""Numerical checks of the small-x expansion  P(u;x) = sum_{j,l} a_j(u) b_l(u) kappa_v x^{E_v} G_v(pi n x), v=u+j+l/n.
(1) three-term recursion for a_j, b_l against the eigenvector equation D^{-1}XD = EX with q-exponentials (Galois numbers).
(2) kappa_v=n^{E_v-1} kappa~_{1+n(v-1)};  kappa_{v+1}/kappa_v;  relation of kappa to the coefficient tau;  G_v(lambda)=G~_{1+n(v-1)}(lambda/n).
(3) the Legendre coefficient in tau by numerical continuation.
(4) integers u=M: sum_M P(M;x)=1, sum_M M P(M;x)=x.   (5) complex u: duality D_{1/n}^2 P = (1/n) D_1^2 P~(n.;nx), which tests the shifts l/n.
Control: b_l=0 for l>0 in (5).   Ball arithmetic (python-flint); lnGamma_2 once per tower, then the shift relation."""
import sys
from functools import lru_cache
from multiprocessing import Pool
from flint import acb, arb, ctx
ctx.prec=260
I=acb(0,1); PI=arb.pi(); e=lambda z:(2*PI*I*z).exp(); ga=lambda z:acb(z).gamma()
E=lambda v,n: v+n*v*(v-1)
def row(u,n,J,dual):
    """a_j(u) (dual=0) or b_l(u) (dual=1), j<=J, from the three-term recursion at fixed v=u+J1 h."""
    w=e(1/n) if dual else e(n); h=1/n if dual else arb(1)
    x0=e(u); U0=w*x0 if dual else e(n*u)       # U(u+i h)=U0 w^i, Y=c S^h
    W=[w**i for i in range(-J-1,2*J+4)]; pw=lambda i:W[i+J+1]
    c=[w*(1-x0*pw(i)) if dual else 1-U0*pw(i+1) for i in range(J+2)]
    out=[acb(1)]
    for J1 in range(1,J+1):
        f1,f2=acb(1),acb(0)
        for k in range(1,J1+1):
            i=J1-k; Ui=1/(U0*pw(i))
            f1,f2=(2*(1-Ui)*c[i]*f1+c[i]*c[i+1]*Ui/w*f2)/((pw(k)-1)*(1/Ui-pw(1-k)*Ui)),f1
        out.append(f1)
    return out
def row_eig(u,n,J,dual):
    w=e(1/n) if dual else e(n); h=1/n if dual else arb(1)
    c=lambda x: w*(1-e(x)) if dual else 1-e(n*(x+1))
    G=[acb(1),acb(2)]
    for k in range(1,J+1): G.append(2*G[k]+(w**k-1)*G[k-1])
    f=[acb(1)]; v=u+J*h
    for k in range(1,J+1):
        x=v-k*h; s=acb(0); p=acb(1)
        for i in range(1,k+1): p*=c(x+(i-1)*h)/(1-w**i); s+=G[i]*p*f[k-i]
        f.append(s/((PI*I*(E(v,n)-E(x,n))).exp()-1))
    return f[J]
def lnG2(z,n):
    """log Gamma_2(z|1,n); expansion at 0 on [0,eps] is avoided by Gauss-Legendre panels away from 0"""
    c=acb(0)
    while z.real<1: c+=(ga(z)/(2*PI).sqrt()).log(); z=z+n
    B=z*z/(2*n)-(1+n)*z/(2*n)+(1+3*n+n*n)/(12*n); q=(1+n)/2-z
    old=ctx.prec; ctx.prec=420
    f=lambda t,_:((-z*t).exp()/((1-(-t).exp())*(1-(-n*t).exp()))-1/(n*t*t)-q/(n*t)-B*(-t).exp())/t
    d=arb(2)**-60; s=acb(0); pts=[d,arb("0.01"),1,3,8,20,45,90,180]
    # on [0,d] the integrand is C+O(t)
    s+=f(acb(d/2),0)*d
    for a,b in zip(pts,pts[1:]): s+=acb.integral(f,a,b,rel_tol=arb(2)**-130,abs_tol=arb(2)**-130)
    ctx.prec=old
    return c+s-1/(2*n*arb(180)**2)-q/(180*n)
def lg(v,n):
    x=n*v; return lnG2(acb(1+2*x),n)+lnG2(acb(2-n+2*x),n)-4*lnG2(acb(1+x),n)-lnG2(acb(1+n+x),n)-lnG2(acb(2-n+x),n)
_c={}
def kappa(v,n):
    k=str(n)
    if k not in _c: _c[k]=lg(acb(0),n)
    return (n*v*(v-1)*(2*PI*n).log()+v*(2*PI).log()+lg(v,n)-_c[k]).exp()/ga(v+1)
def r1(v,n):     # kappa_{v+1}/kappa_v
    x=n*v
    return ((2*PI*n).log()*2*x).exp()*ga(1+x)**4*ga(1+x+n)*ga(2+x-n)/((v+1)*ga(1+2*x)*ga(2+2*x)*ga(1+2*x+n)*ga(2+2*x-n))
def rh(v,n):     # kappa_{v+1/n}/kappa_v by duality
    m=1/n; V=1+n*(v-1); return ((E(v+m,n)-E(v,n))*n.log()).exp()*r1(V,m)
def tau(w,n):
    y=n*(w-1); return ga(2*y+1+n)/ga(y+n)*ga(2*y+2-n)/ga(y+2-n)*(2*y+1)*(2*y*arb(2).log()).exp()*ga(y+arb(1)/2)**2/ga(y+1)**2
def rr(s,n):
    d=[2*s-n+i for i in range(-2,5)]; D=lambda i:d[i+2]; g=s*(s+1-n)
    return (s*(s-n)*(s-1)*(s+1-n)/(D(-2)*D(-1)*D(0)*D(1)), n*(n-2)*g/(D(-2)*D(0)*D(1)*D(2)),
     -2*g*(s*s+s-n*s+n*n-2*n)/(D(-1)*D(0)*D(2)*D(3)), n*(n-2)*g/(D(0)*D(1)*D(2)*D(4)),
     s*(s+1)*(s+1-n)*(s+2-n)/(D(1)*D(2)*D(3)*D(4)))
def block(v,n,m):   # coefficients of lambda^{2i}, i<=m
    R={k:rr(n*v+k,n) for k in range(-2*m,2*m+1)}; c={0:acb(1)}; out=[acb(1)]
    for i in range(1,m+1):
        new={}
        for k,f in c.items():
            for j,q in zip((-2,-1,0,1,2),R[k]): new[k+j]=new.get(k+j,0)+q*f
        c={k:f/(2*n*i-k*(k+2*n*v+1-n)) for k,f in new.items()}; out.append(sum(c.values(),acb(0)))
    return out
def P(u,x,n,vmax,m,dual=True,k0=None):
    J=int(vmax)+1; L=int(vmax*float(n))+1 if dual else 0
    a=row(u,n,J,0); b=row(u,n,L,1); l2=(PI*n*x)**2; tot=acb(0); k=kappa(u,n) if k0 is None else k0
    for l in range(L+1):
        v=u+l/n; q=k
        for j in range(J+1):
            if j+l/float(n)<=vmax:
                h=acb(0)
                for g in reversed(block(v,n,m)): h=h*l2+g
                tot+=a[j]*b[l]*q*(E(v,n)*x.log()).exp()*h
            q*=r1(v,n); v=v+1
        k*=rh(u+l/n,n)
    return tot
def S(z): 
    z=abs(acb(z)); return "%.1e"%float(z.mid()+z.rad())
def check(name):
    n={"1/sqrt2":1/arb(2).sqrt(),"sqrt3":arb(3).sqrt()}[name]; o=["n = "+name]
    u=acb(arb("0.37"),arb("0.3")); nt=1/n; vt=lambda v:1+n*(v-1)
    o.append(" (1) "+" ".join(S(row(u,n,J,d)[J]/row_eig(u,n,J,d)-1) for d in (0,1) for J in (1,2,5,9)))
    k=kappa(u,n)
    o.append(" (2) "+" ".join([S(((E(u,n)-1)*n.log()).exp()*kappa(vt(u),nt)/k-1),S(kappa(u+1,n)/k/r1(u,n)-1),
       S(((E(u,n)-E(u-1,n))*(PI*n).log()).exp()/tau(u,n)/r1(u-1,n)-1),
       S(max((p/(q*nt**(2*i))-1 for i,(p,q) in enumerate(zip(block(u,n,10),block(vt(u),nt,10)))),key=lambda z:float(abs(z).mid())))]))
    import mpmath as mp                                           # (3)
    mp.mp.dps=25; y=mp.mpc('0.61','0.2'); z0=mp.mpf(2)
    Q=lambda z: z**(-y-1)*mp.hyp2f1((y+1)/2,(y+2)/2,y+1.5,-1/z**2); A=lambda z: z**y*mp.hyp2f1(-y/2,(1-y)/2,0.5-y,-1/z**2)
    F=mp.odefun(lambda t,Y:[-Y[1],-((y*(y+1)*Y[0]-2*(z0-t)*Y[1])/(1+(z0-t)**2))],0,[Q(z0),mp.diff(Q,z0)],tol=mp.mpf(10)**-18)(4)
    sl=mp.lu_solve(mp.matrix([[A(z0),Q(z0)],[-mp.diff(A,z0),-mp.diff(Q,z0)]]),mp.matrix(F))
    o.append(" (3) "+mp.nstr(abs(sl[0]/((2*y+1)*4**y*mp.gamma(y+.5)**2/mp.gamma(y+1)**2)-1),2))
    x=arb("0.6"); p=[P(acb(M,arb("1e-32")),x,n,9-M,20,False).real for M in range(9)]
    o.append(" (4) sum-1 "+S(sum(p)-1)+"  mean-x "+S(sum(M*q for M,q in enumerate(p))-x)+"  P(X=0) = "+p[0].str(12,radius=False))
    x=arb("0.4"); u=acb(arb("0.2"),arb("0.3")); dd=lambda f,h: f(u+h)-2*f(u)+f(u-h)
    for d in (True,False):
        l=dd(lambda t:P(t,x,n,7,14,d),1/n); r=dd(lambda t:P(n*t,n*x,nt,7*max(float(n),1)+1,14,d),arb(1))/n
        o.append((" (5) " if d else " control ")+l.str(8,radius=False)+"  difference "+S(l-r))
    return "\n".join(o)
if __name__=="__main__":
    with Pool(2) as pool:
        for r in pool.imap(check,("1/sqrt2","sqrt3")): print(r,flush=True)
