"""t -> -infinity, a=sqrt(-t), d=a^{-3}, xi=w/a, n=beta/2.  Mode of index c, s=e^{-2 pi i c}:
 V_c=A a^{mu} C(c) (8a^3)^{-c^2/n} e^{-4i c a^3/3+i pi c(p+n-1)/(2n)} ((xi-i)/(xi+i))^c (xi^2+1)^{p/2} (1+sum_k v_k(xi) d^k),
 C(c)=lim N^{c^2/n} prod_{j<N} Gamma(1+p/2+nj)^2/(Gamma(1+p/2+nj+c)Gamma(1+p/2+nj-c)),   A independent of c and t,
 so V_c(+inf)=A a^{mu-p}...; mu=-3c^2/n+p(p+2+2n)/(4n).  Printed A: absolute for p=0, relative to t=-6 for p!=0.
C(c), the phase and the power of 8 come from matching parabolic cylinder functions at w=+-ia with the shift c->c-n (RH problem).
1. expansion of the backward equation: power of a and v_k (exact in c,n,p).  2. F(t;s)=sum_k V_{b+k}(+inf) against the solver."""
import numpy as np, mpmath as mp, sys
from multiprocessing import Pool
def expansion_full(c,n,p,K): return expansion(c,n,p,K,True)
def expansion(c,n,p,K,full=False):
    """f=sum f[sg,j](xi-sg i)^-j (j=0: constant, sg=1).  (1+xi^2)v_k'=(-mu/2+3(k-1)/2)v_{k-1}+(xi/2)D v_{k-1}+D^2 v_{k-1}/n, D=d+(ln X)'.
    The residue of v_k' at i must vanish: k=1 gives mu, k>1 the constant term of v_{k-1}."""
    J=mp.mpc(0,1)
    def add(f,g,a=1):
        h=dict(f)
        for k,v in g.items(): h[k]=h.get(k,0)+a*v
        return h
    def pole(f,r):                                                            # f/(xi-r i)
        h={}
        for (s,j),v in f.items():
            if j==0: h[r,1]=h.get((r,1),0)+v
            elif s==r: h[s,j+1]=h.get((s,j+1),0)+v
            else:                                                             # (xi-si)^-j (xi+si)^-1, 1/((xi-si)(xi+si))=(1/2si)(1/(xi-si)-1/(xi+si))
                q=1/(2*s*J); w=v
                for m in range(j,0,-1): w*=q; h[s,m]=h.get((s,m),0)+w; w=-w
                h[r,1]=h.get((r,1),0)+w
        return h
    def D(f):
        h={(s,j+1):-j*v for (s,j),v in f.items() if j}
        return add(add(h,pole(f,1),c+p/2),pole(f,-1),p/2-c)
    def X(f):
        h={}
        for (s,j),v in f.items():
            k=(1,0) if j==1 else (s,j-1); h[k]=h.get(k,0)+v; h[s,j]=h.get((s,j),0)+s*J*v
        return h
    v={(1,0):mp.mpc(1)}; mu=0; out=[]; fs=[v]
    for k in range(1,K+2):
        def rhs(f,mu): f1=D(f); g=add(add({q:(-mu/2+mp.mpf(3*(k-1))/2)*x for q,x in f.items()},X(f1),mp.mpf(1)/2),D(f1),1/n); return pole(pole(g,1),-1)
        r=rhs(v,mu)[1,1]
        if k==1: mu=4*J*r
        else: v=add(v,{(1,0):-r*4*J/(3*(k-1))}); out.append(v[1,0]); fs.append(v)
        g=rhs(v,mu); assert abs(g[1,1])+abs(g[-1,1])<1e-20*(1+max(abs(x) for x in g.values())); v={(s,j-1):-x/(j-1) for (s,j),x in g.items() if j>1}
    return fs if full else (mu,out)
def solver(a):
    from stokes_shift import solve
    n,s,p,ts=a; sol=solve(n,s,p,ts,K=170,h=0.02); return [complex(sum(sol[3][t])) for t in ts]
def lnC(c,n,p):                                                             # log of C(c)
    q=1+p/2; return tail(lambda j:2*mp.loggamma(q+n*j)-mp.loggamma(q+n*j+c)-mp.loggamma(q+n*j-c),lambda N:c*c/n*mp.log(N),30)
def tail(f,g,N0,m=9):
    x=[];acc=mp.mpf(0); last=0
    for i in range(m):
        N=N0*2**i; acc+=mp.fsum(f(mp.mpf(j)) for j in range(last,N)); last=N; x.append(acc+g(N))
    for k in range(1,m): x=[(2**k*x[i+1]-x[i])/(2**k-1) for i in range(len(x)-1)]
    return x[-1]
if __name__=="__main__":
    mp.mp.dps=30; K=5
    for N,q in ((.7,0),(.7,.6),(1.4,-.4)):
        N,q=mp.mpf(N),mp.mpf(q); m0=expansion(mp.mpf(0),N,q,1)[0]
        print("n=%s p=%s: mu(0)=%s, mu(0)-p(p+2+2n)/(4n) and mu(c)-mu(0)+3c^2/n = %s"%(mp.nstr(N,3),mp.nstr(q,3),mp.nstr(m0,12),[mp.nstr(m0-q*(q+2+2*N)/(4*N),3)]+[mp.nstr(mp.chop(expansion(mp.mpf(c),N,q,1)[0]-m0+3*mp.mpf(c)**2/N),6) for c in (.3,-1.2)]))
    ts=[-3.0,-4.5,-6.0]; cs=[(0.7,0.4,0),(np.sqrt(2),0.5,0),(0.7,0.4,0.6),(np.sqrt(3),0.6,-0.4),(1.0,0.3,0.6),(0.5,0.5,1.3),(0.7,0.5+0.3j,0),(0.8,0.5-0.3j,0.5),(0.5,0.4+0.2j,0),(1/3,0.5,0)]
    with Pool(10) as P: R=P.map(solver,[(N,s,q,ts) for N,s,q in cs]+[(N,0.9,q,ts) for N,s,q in cs],chunksize=1)
    def model(N,s,q,t,K,noshift=False):
        N=mp.mpf(N); q=mp.mpf(q); a=mp.sqrt(-t); b=-mp.log(s)/(2j*mp.pi); S=0
        for k in range(-4,5):
            C=b+k; key=(float(N),float(q),s,k)
            if key not in memo: memo[key]=(lnC(C,N,q),)+expansion(C,N,q,5)
            LC,mu,v=memo[key]
            S+=mp.exp(LC-C*C/N*mp.log(8)+mu*mp.log(a)-4j*C*a**3/3+1j*mp.pi*C*((0 if noshift else q)+N-1)/(2*N))*(1+sum(v[i]*a**(-3*(i+1)) for i in range(K)))
        return S
    memo={}
    for i,(N,s,q) in enumerate(cs):
        print("n=%.4f p=%s: F(t;s)/F(t;0.9) over the prediction, minus 1, s=%s"%(N,q,s))
        for j,t in enumerate(ts):
            r=lambda k,**o:complex(R[i][j]/R[i+len(cs)][j]/(model(N,s,q,t,k,**o)/model(N,.9,q,t,k,**o))-1)
            print("   t=%.1f  orders 0,1,3,5: %s   phase without p: %.0e"%(t,["%.1e"%abs(r(k)) for k in (0,1,3,5)],abs(r(5,noshift=True))), "  A=%.9g"%((R[i][j]/complex(model(N,s,q,t,5))).real*(-t)**(q/2)/((R[i][2]/complex(model(N,s,q,ts[2],5))).real*(-ts[2])**(q/2) if q else 1)))
