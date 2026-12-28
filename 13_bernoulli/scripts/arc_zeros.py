# zeros in s of E[s^X], X=#points of circular beta-ensemble in an arc. Even beta: exact expansion; other beta: N=3,4 product quadrature
import numpy as np, itertools, mpmath as mp
from collections import defaultdict
mp.mp.dps=60
def poly_even(N,k):
    # prod |zi-zj|^{2k} = prod_{i<j} [-(zi-zj)^2/(zi zj)]^k as Laurent polynomial
    P={(0,)*N:1}
    for i in range(N):
        for j in range(i+1,N):
            for _ in range(k):
                Q=defaultdict(int)
                for e,c in P.items():
                    l=list(e); Q[e]+=2*c
                    l[i]+=1;l[j]-=1; Q[tuple(l)]-=c
                    l[i]-=2;l[j]+=2; Q[tuple(l)]-=c
                P={e:c for e,c in Q.items() if c}
    R=defaultdict(int)
    for e,c in P.items(): R[tuple(sorted(map(abs,e)))]+=0
    S=defaultdict(int)
    for e,c in P.items(): S[tuple(sorted(e))]+=c
    return S
def gen_even(S,N,th):
    a=lambda m: mp.mpf(th)/(2*mp.pi) if m==0 else mp.sin(m*th/2)/(mp.pi*m)
    tot=[mp.mpf(0)]*(N+1)
    A={}
    for e,c in S.items():
        p=[mp.mpf(1)]
        for m in e:
            x=A.setdefault(m,a(m)); y=(1 if m==0 else 0)-x
            q=[mp.mpf(0)]*(len(p)+1)
            for i,v in enumerate(p): q[i]+=v*y; q[i+1]+=v*x
            p=q
        for i in range(N+1): tot[i]+=c*p[i]
    return tot
def show(tag,tot):
    z=mp.polyroots(tot[::-1],maxsteps=500,extraprec=400)
    im=max(abs(mp.im(x))/abs(x) for x in z)
    print(tag,'max|Im|/|s| = %s'%mp.nstr(im,3),' zeros',[mp.nstr(x,4) for x in z],flush=True)
for N,k in ((3,2),(4,2),(5,2),(3,3),(4,3),(3,5)):
    S=poly_even(N,k)
    for f in (.1,.3,.5): show('beta=%d N=%d arc=%.1f'%(2*k,N,f),gen_even(S,N,2*mp.pi*f))
# generic beta, N=3: fix nothing, Gauss-Legendre on ordered cells
def gl(a,b,m): x,w=np.polynomial.legendre.leggauss(m); return (a+b)/2+(b-a)/2*x,(b-a)/2*w
def cell(kin,kout,L,beta,m=60):
    # ordered points: kin in (0,L), kout in (L,2pi); nested ordered simplex via products (Duffy) 
    x,w=gl(0,1,m)
    def simplex(k,a,b):
        if k==0: return np.zeros((1,0)),np.ones(1)
        G=np.array(list(itertools.product(range(m),repeat=k))); u=x[G]; W=w[G].prod(1)
        # t_k largest = u1^(1/..): use t1=u1, t2=t1*u2...
        t=np.cumprod(u,1); J=np.ones(len(G))
        for i in range(k-1): J*=t[:,i]
        return a+(b-a)*t,W*J*(b-a)**k
    p,wp=simplex(kin,0,L); q,wq=simplex(kout,L,2*np.pi)
    def D(t):
        r=np.ones(len(t))
        for i in range(t.shape[1]):
            for j in range(i+1,t.shape[1]): r=r*np.abs(2*np.sin((t[:,i]-t[:,j])/2))
        return r**beta
    dp=D(p)*wp; dq=D(q)*wq; r=np.ones((len(p),len(q)))
    for i in range(kin):
        for j in range(kout): r*=np.abs(2*np.sin((p[:,i][:,None]-q[:,j][None])/2))
    return dp@(r**beta)@dq
for beta in (.05,.3,.7,1,1.5,2,2.7,3.3,5,9):
    for f in (.1,.3,.5):
        res=[]
        for m in (40,64):
            res.append([cell(k,3-k,2*np.pi*f,beta,m) for k in range(4)])
        a,b=res; a=np.array(a)/sum(a); b=np.array(b)/sum(b)
        r=np.roots(b[::-1]); print('beta=%.2f N=3 arc=%.1f  quad err %.0e  max|Im|/|s| %.2e'%(beta,f,abs(a-b).max(),max(abs(r.imag)/abs(r))),np.round(r,4),flush=True)
