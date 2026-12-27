"""Edge equation V_t+(1/n)V_ww+(t-w^2)V_w+p w V=0, n=beta/2, V ~ F w^p at w=+inf, V ~ s F |w|^p at w=-inf.
Growing part of V around arg w=+-2pi/3: A_pm(t;s) exp(n(w^3/3-tw)) w^(n-2-p)(1+O(1/w)), principal branch.
Test: a_+(t;w s)=a_-(t;s), w=e^{2 pi i n}, for a_pm=A_pm e^{+-i pi(n-p)}/(1-s e^{-+i pi p}).  A_-(t;s)=conj A_+(t;conj s).
Solver: V=(w^2+L^2)^(p/2) Y on the real line, w=L cot(alpha/2), Fourier-Galerkin for Y (five bands), Magnus order 4 with Pade(2,2),
560 bits; lengths scale as n^(-1/3). V is continued into the sector by a Chebyshev series and fitted there by both formal series.
Any initial function at t=T relaxes to the solution like exp(-(4/3)T^(3/2)n)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ.setdefault("VECLIB_MAXIMUM_THREADS","1")
import numpy as np
from multiprocessing import Pool
P=np.polynomial.polynomial
import mpmath as mp
try:
    import gmpy2; gmpy2.get_context().precision=560; conv=lambda z:gmpy2.mpc(gmpy2.mpfr(mp.nstr(mp.re(z),170)),gmpy2.mpfr(mp.nstr(mp.im(z),170)))
except ImportError: conv=mp.mpc
mp.mp.prec=560
def solve(n,s,p,ts,K=950,L=6,T=12.0,h=0.02):
    sc=n**(-1/3); L=L*sc; T=T*sc**2; h=h*sc**2; N=2*K+1; g=mp.log(mp.mpmathify(s))/(2*mp.pi); n=mp.mpf(n); d=[mp.mpc(g.real,g.imag+k) if isinstance(g,mp.mpc) else mp.mpc(g,k) for k in range(-K,K+1)]
    S={0:mp.mpf(1)/2,1:-mp.mpf(1)/4,-1:-mp.mpf(1)/4}; C={0:mp.mpf(1)/2,1:mp.mpf(1)/4,-1:mp.mpf(1)/4}; z=mp.mpc(0)
    Dw={j:[-2*S[j]/L*d[c] for c in range(N)] for j in S}                          # band j: entry (row c+j, column c)
    L0={j:[z]*N for j in range(-2,3)}
    for a in S:
        for b in S:
            for c in range(N):
                if 0<=c+b<N: L0[a+b][c]+=Dw[a][c+b]*Dw[b][c]/n
    for j in C:
        for c in range(N): L0[j][c]+=2*L*C[j]*d[c]                             # -w^2 d/dw=2L cos^2(alpha/2) d/dalpha
    Com={1:[1j*x for x in d],-1:[-1j*x for x in d]}
    if p:                                                                        # terms of h=p w/(w^2+L^2)=p sin(alpha)/(2L)
        p=mp.mpf(p); sn={1:mp.mpc(0,-.5),-1:mp.mpc(0,.5)}; cs={1:mp.mpf(1)/2,-1:mp.mpf(1)/2}
        mul=lambda a,b:{k:sum(a[i]*b[k-i] for i in a if k-i in b) for k in range(-2,3)}
        h1=mul(sn,S); h0=mul(S,cs); hh2=mul(sn,sn)
        for j in range(-2,3):                                                    # (2h d_w+h'+h^2)/n+L^2 h
            for c in range(N): L0[j][c]+=(-2*p/L**2*h1[j]*d[c]-p/L**2*h0[j]+p*p/(4*L*L)*hh2[j])/n
        for j in (1,-1):
            for c in range(N): L0[j][c]+=p*L/2*sn[j]; Dw[j][c]+=p/(2*L)*sn[j]; Com[j][c]+=p*cs[j]
    M=4*K; al=[2*mp.pi*(m+mp.mpf(1)/2)/M for m in range(M)]; q=mp.sqrt(n*mp.sqrt(T))
    f=[(1+(mp.mpmathify(s)-1)*mp.erfc(q*(L*mp.cot(a/2)+mp.sqrt(T)))/2)*mp.exp(-g*a) for a in al]
    fc=[conv(x) for x in f]; ph=[conv(mp.expj(-2*mp.pi*m/(2*M))) for m in range(2*M)]
    V=[sum((fc[m]*ph[(k*(2*m+1))%(2*M)] for m in range(M)),conv(0))/M for k in range(-K,K+1)]
    L0,Dw,Com=[{j:[conv(x) for x in v] for j,v in A.items()} for A in (L0,Dw,Com)]; zero=[conv(0)]*N; r=mp.mpc(3,mp.sqrt(3)); R=(conv(r),conv(mp.conj(r)))
    def solveband(O,r,y):                                                         # (r-O)x=y, five bands, no pivoting (r-O is accretive)
        D=[r-x for x in O[0]]; l1=[-x for x in O[1]]; l2=[-x for x in O[2]]; u1=[-x for x in O[-1]]; u2=[-x for x in O[-2]]; y=list(y)
        for c in range(N-1):                                                      # u1[c]: entry (c-1,c)
            m=l1[c]/D[c]; D[c+1]-=m*u1[c+1]; y[c+1]-=m*y[c]
            if c+2<N:
                u1[c+2]-=m*u2[c+2]; m=l2[c]/D[c]; l1[c+1]-=m*u1[c+1]; D[c+2]-=m*u2[c+2]; y[c+2]-=m*y[c]
        for c in range(N-1,-1,-1):
            v=y[c]
            if c+1<N: v-=u1[c+1]*y[c+1]
            if c+2<N: v-=u2[c+2]*y[c+2]
            y[c]=v/D[c]
        return y
    out={}; t=T; tg=sorted(ts,reverse=True)
    while tg:
        hh=min(h,t-tg[0]); H=conv(mp.mpf(hh)); Ht=conv(mp.mpf(hh)*(mp.mpf(t)-mp.mpf(hh)/2)); H3=conv(mp.mpf(hh)**3/12)
        O={j:[H*a+Ht*b+H3*c for a,b,c in zip(L0[j],Dw.get(j,zero),Com.get(j,zero))] for j in L0}
        y=solveband(O,R[1],solveband(O,R[0],V))
        for j in O:
            for c in range(max(0,-j),min(N,N-j)): V[c+j]+=12*O[j][c]*y[c]
        t-=hh
        if abs(t-tg[0])<1e-12: t=tg.pop(0); out[t]=list(V)
    return K,g,L,out
def F(sol,t): return complex(sum(sol[3][t]))                                     # V(+inf,t)=E[s^X]
W0=np.array([r*np.exp(1j*np.radians(a)) for r in np.linspace(3.2,4.4,9) for a in (122,127,132,137,142)])
def ev(sol,t,n,p,a0=-7.0,b0=0.5,m=270):                                          # Chebyshev continuation; also returns the size of its last terms
    K,g,L,out=sol; W=W0*n**(-1/3); a0=a0*n**(-1/3); b0=b0*n**(-1/3); c0=mp.mpf(a0+b0)/2; r0=mp.mpf(b0-a0)/2; th=[mp.pi*(i+mp.mpf(1)/2)/m for i in range(m)]; vals=[]
    for u in th:
        a=2*mp.atan2(L,c0+r0*mp.cos(u)); e=conv(mp.expj(a)); v=conv(0)
        for x in reversed(out[t]): v=v*e+x
        x0=c0+r0*mp.cos(u); vals.append(v*conv((x0*x0+L*L)**(mp.mpf(p)/2))*conv(mp.exp(g*a)*mp.expj(-K*a)))
    co=[sum((vals[i]*conv(mp.cos(k*th[i])) for i in range(m)),conv(0))*2/m for k in range(m)]; res=[];tail=0
    for w in W:
        y=conv((mp.mpc(w)-c0)/r0); q0,q=conv(1),y; v=co[0]/2+co[1]*y
        for k in range(2,m): q0,q=q,2*y*q-q0; v+=co[k]*q; 
        tail=max(tail,abs(complex(co[m-1]*q))/abs(complex(v))); res.append(complex(v))
    ev.tail=max(ev.tail,tail); return np.array(res)
ev.tail=0
def series(n,p,d,K,fast):
    m=n-2-p
    A=[np.eye(d+1)[d]]; tt=np.array([0.,1.])
    if fast:
        for k in range(1,K+1):
            q=P.polyder(A[k-1])
            if k>=2: q=P.polysub(q,(m-k+2)*P.polymul(tt,A[k-2]))
            if k>=3: q=P.polyadd(q,(m-k+3)*(m-k+2)/n*A[k-3])
            A.append(np.atleast_1d(q)/k)
    else:
        for k in range(1,K+1):
            q=P.polyder(A[k-1])
            if k>=2: q=P.polyadd(q,(p-k+2)*P.polymul(tt,A[k-2]))
            if k>=3: q=P.polyadd(q,(p-k+3)*(p-k+2)/n*A[k-3])
            A.append(-np.atleast_1d(q)/k)
    return A
def Afit(sol,n,p,ts,deg=10,K=18):
    W=W0*n**(-1/3)
    f=[series(n,p,d,K,1) for d in range(deg+1)]; sl=[series(n,p,d,8,0) for d in range(deg+1)]; R=[];b=[]
    for t in ts:
        e=np.exp(n*(W**3/3-t*W))*W**(n-2-p); wt=1/(np.abs(e)+np.abs(W**p))
        m=[e*sum(P.polyval(t,a)*W**(-k) for k,a in enumerate(A)) for A in f]+[W**p*sum(P.polyval(t,a)*W**(-k) for k,a in enumerate(A)) for A in sl]
        R.append(np.array(m).T*wt[:,None]); b.append(ev(sol,t,n,p)*wt)
    R=np.vstack(R); b=np.concatenate(b); c=np.linalg.lstsq(R,b,rcond=1e-10)[0]; return c[:deg+1],np.linalg.norm(R@c-b)/np.linalg.norm(b)
TS=[1.0-j/6 for j in range(13)]
def job(a):
    n,s,p=a; ev.tail=0; ts=[t*n**(-2/3) for t in TS]; c,res=Afit(solve(n,s,p,ts),n,p,ts); return P.polyval(np.array([.6,0,-.6])*n**(-2/3),c),res,ev.tail
if __name__=="__main__":
    from scipy.special import airy
    def FD(t,s,m=60):
        x,q=np.polynomial.legendre.leggauss(m); x=t+(x+1)*8; q=np.sqrt(8*q); A,B=airy(x)[:2]; d=x[:,None]-x+np.eye(m)
        G=(A[:,None]*B-B[:,None]*A)/d; np.fill_diagonal(G,B**2-x*A**2); return np.linalg.det(np.eye(m)-(1-s)*q[:,None]*G*q)
    sol=solve(1.0,0.4,0,[0.0,-1.0]); print("solver against Fredholm determinant, beta=2, s=0.4:",["%.1e"%abs(F(sol,t)-FD(t,.4)) for t in (0.0,-1.0)])
    x=solve(0.7,-1,1,[0.0,-1.0]); print("p=1, s=-1, n=0.7: F(-1)/F(0)-Ai(-1)/Ai(0) = %.1e"%abs(F(x,-1.0)/F(x,0.0)-airy(-1.)[0]/airy(0.)[0]))
    x=solve(1.0,1,2,[0.0,-1.0]); k=lambda t:airy(t)[1]**2-t*airy(t)[0]**2; print("p=2, s=1, n=1: F(-1)/F(0)-K_Ai(-1,-1)/K_Ai(0,0) = %.1e"%abs(F(x,-1.0)/F(x,0.0)-k(-1.)/k(0.)))
    cases=[(0.85,0.25,0),(0.6,0.3+0.5j,0),(0.7,0.4,0.5),(0.6,0.5,-0.4),(0.85,0.3-0.4j,1.3),(1.0,0.3,0.6)]; jobs=[]
    for n,s,p in cases:
        om=np.exp(2j*np.pi*n); u=np.exp(2j*np.pi*p); jobs+=[(n,complex(x),p) for x in (np.conj(s),om*s,s/om,om*s/u,om*s*u)]
    with Pool(10) as pool: R=pool.map(job,jobs,chunksize=1)
    print("a_+(t;s')/a_-(t;s) at t n^(2/3)=.6,0,-.6")
    for i,(n,s,p) in enumerate(cases):
        r=R[5*i:5*i+5]; a=lambda j:r[j][0]*np.exp(1j*np.pi*(n-p))/(1-jobs[5*i+j][1]*np.exp(-1j*np.pi*p)); am=np.conj(a(0))
        print("n=%.4f s=%s p=%s  largest fit residual %.0e"%(n,s,p,max(x[1] for x in r)))
        for j,l in enumerate(("s'=ws","control s'=s/w","control s'=w e^{-2pi i p}s","control s'=w e^{2pi i p}s"),1):
            if j<3 or p: print("   %-27s"%l,np.round(a(j)/am,6))
