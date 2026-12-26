"""Direct computation of the continued integral, without any phase rule.
Strings are carried along explicit disjoint contours while theta_1 moves on a half circle round theta_2; the argument of every pair
factor 2 sin((z_k-z_j)/2) is followed numerically in t from its value 0 at t=0.  Ordered points of a string: Duffy coordinates
s_k=sigma_k, s_j=sigma_j s_{j+1}; Gauss-Legendre nodes after the substitution sigma=smoothstep(x) (end-point singularities)."""
import numpy as np
from functools import lru_cache
from itertools import product, combinations

GRADE=[3]            # end-point grading of the nodes
@lru_cache(None)
def nodes(n):
    q=GRADE[0]
    x,w=np.polynomial.legendre.leggauss(n); x=(x+1)/2; w=w/2
    from math import comb
    # I_x(q,q), a polynomial of degree 2q-1
    deg=2*q-1
    s=sum(comb(deg,j)*x**j*(1-x)**(deg-j) for j in range(q,deg+1))
    ds=(x*(1-x))**(q-1)*deg*comb(deg-1,q-1)
    return s,w*ds

@lru_cache(None)
def simplex(k, n):
    """unique values of the ordered parameters s_1<..<s_k, index arrays into them, and weights (with Duffy jacobian)"""
    if k==0: return [],[],np.ones(1)
    x,w=nodes(n)
    idx=np.indices((n,)*k).reshape(k,-1)       # idx[j] = node of sigma_{j+1}
    W=np.ones(n**k)
    for j in range(k): W*=w[idx[j]]*x[idx[j]]**j
    vals=[None]*k; ind=[None]*k
    v=np.ones(1)
    for j in range(k-1,-1,-1):
        v=np.multiply.outer(v,x).ravel()       # indices (sigma_k,...,sigma_{j+1})
        vals[j]=v
        code=0
        for l in range(k-1,j-1,-1): code=code*n+idx[l]
        ind[j]=code
    return vals,ind,W

# ---------------------------------------------------------------- contours
class Config:
    """N=3 or N=2.  theta2=0, theta1=theta2 +- d e^{i pi (1-t)}.  sign=+1: theta1 passes above theta2, -1: below."""
    def __init__(s,N,d=0.55,th3=2.3,H=0.8,sign=1):
        s.N,s.d,s.th2,s.th3,s.H,s.sign=N,d,0.0,th3,H,sign
        s.a=th3-2*np.pi if N==3 else -2*np.pi
    def th1(s,t): return s.th2+s.d*np.exp(1j*s.sign*np.pi*(1-t))
    def path(s,which,t,u):
        "point and derivative of contour `which` (0 ends at theta1, 1 from theta1 to theta2, 2 from theta2 to theta3)"
        th1=s.th1(t); h=s.sign*s.H*np.sin(np.pi*t/2)
        if which==0:
            if s.N==3: return s.a+(th1-s.a)*u+1j*h*np.sin(np.pi*u), (th1-s.a)+1j*h*np.pi*np.cos(np.pi*u)
            return s.a+(th1-s.a)*u-1j*h*np.sin(2*np.pi*u), (th1-s.a)-2j*h*np.pi*np.cos(2*np.pi*u)
        if which==1: return th1+(s.th2-th1)*u, (s.th2-th1)*np.ones_like(u)
        return s.th2+(s.th3-s.th2)*u-1j*h*np.sin(np.pi*u), (s.th3-s.th2)-1j*h*np.pi*np.cos(np.pi*u)

MAXJUMP=[0.0]
def tracked(zfun_j,zfun_k,T):
    "continued log(2 sin((z_k(t)-z_j(t))/2)) at t=1, arg=0 at t=0 (z_j<z_k there)"
    prev=2*np.sin((zfun_k(0.)-zfun_j(0.))/2)
    assert np.all(prev.real>0) and np.max(np.abs(prev.imag))<1e-12
    ang=np.zeros(prev.shape)
    for i in range(1,T+1):
        t=i/T
        cur=2*np.sin((zfun_k(t)-zfun_j(t))/2)
        inc=np.angle(cur*np.conj(prev)); MAXJUMP[0]=max(MAXJUMP[0],np.abs(inc).max())
        ang+=inc; prev=cur
    return np.log(np.abs(prev))+1j*ang

class Direct:
    """all pair logarithms are computed once; integrals for any types/exponents are then tensor contractions"""
    def __init__(s,cfg,lengths,n,T=160):
        s.cfg,s.lengths,s.n,s.T=cfg,lengths,n,T      # lengths=(k1,k2,k3); k3=0 for N=2
        s.S=[simplex(k,n) for k in lengths]
        s.ikept=[cfg.th1(1.0), cfg.th2]+([cfg.th3] if cfg.N==3 else [])
        s.L={}
        c=cfg
        def zs(X,j):                   # z(t) of point j of string X, over unique values
            u=s.S[X][0][j]; return lambda t:c.path(X,t,u)[0]
        def zk(r):
            return (lambda t:np.atleast_1d(c.th1(t))) if r==0 else (lambda t:np.atleast_1d(complex([c.th2,c.th3][r-1])))
        for X in range(3):
            for Y in range(X,3):
                for j in range(lengths[X]):
                    for l in range(lengths[Y]):
                        if X==Y and l<=j: continue
                        a=zs(X,j); b=zs(Y,l)
                        if X==Y:      # both functions of the same sigma's: evaluate on the string's full node set
                            ij=s.S[X][1][j]; il=s.S[X][1][l]
                            s.L['uu',X,j,l]=tracked(lambda t:a(t)[ij], lambda t:b(t)[il], T)
                        else:
                            s.L['bb',X,j,Y,l]=tracked(lambda t:a(t)[:,None], lambda t:b(t)[None,:], T)
            for j in range(lengths[X]):        # unkept - kept; side: is the kept point to the right of string X at t=0
                for r in range(cfg.N):
                    right = (r==0 and X==0) or (r==1 and X in (0,1)) or (r==2)
                    a=zs(X,j); b=zk(r)
                    s.L['uk',X,j,r]=tracked(a,b,T) if right else tracked(b,a,T)
        s.kk={(r,r2):tracked(zk(r),zk(r2),T)[0] for r in range(cfg.N) for r2 in range(r+1,cfg.N)}
    def value(s,types,ktypes,g,mu):
        "types: tuple of 3 tuples of letters 0/1; ktypes: types of theta_1..theta_N"
        c=s.cfg; U=[]
        for X in range(3):
            vals,ind,W=s.S[X]; k=s.lengths[X]; u=W.astype(complex); ex=np.zeros(len(W),complex)
            for j in range(k):
                z,dz=c.path(X,1.0,vals[j]); u*=dz[ind[j]]; ex+=1j*mu*z[ind[j]]
                for r in range(c.N):
                    if ktypes[r]==types[X][j]: ex+=g[types[X][j]]*s.L['uk',X,j,r][ind[j]]
                for l in range(j+1,k):
                    if types[X][l]==types[X][j]: ex+=g[types[X][j]]*s.L['uu',X,j,l]
            U.append(u*np.exp(ex))
        B={}
        for X,Y in ((0,1),(0,2),(1,2)):
            E=None
            ix=s.S[X][1]; iy=s.S[Y][1]
            for j in range(s.lengths[X]):
                for l in range(s.lengths[Y]):
                    if types[X][j]!=types[Y][l]: continue
                    term=g[types[X][j]]*s.L['bb',X,j,Y,l][ix[j]][:,iy[l]]
                    E=term if E is None else E+term
            B[X,Y]=None if E is None else np.exp(E)
        k=sum(g[ktypes[r]]*v for (r,r2),v in s.kk.items() if ktypes[r]==ktypes[r2])
        const=np.exp(k+1j*mu*sum(s.ikept))
        return const*contract(U,B)

def contract(U,B):
    u1,u2,u3=U
    M=lambda X,Y,m,n: B[X,Y] if B[X,Y] is not None else np.ones((m,n))
    n1,n2,n3=len(u1),len(u2),len(u3)
    inner=(M(0,1,n1,n2)*u2[None,:])@M(1,2,n2,n3)
    return np.einsum('a,c,ac,ac->',u1,u3,M(0,2,n1,n3),inner,optimize=True)

# ---------------------------------------------------------------- real integrals of the right side
class Real:
    "integrals of w_mu over ordered points in real intervals; arbitrary types; no phases"
    def __init__(s,th1,th2,th3,N,n):
        s.N,s.n=N,n; s.th1,s.th2,s.th3=th1,th2,th3
        s.kept=[th1,th2]+([th3] if N==3 else [])
        lo=(th3-2*np.pi) if N==3 else (th1-2*np.pi)
        s.iv=[(lo,th2),(th2,th1),(th1,th3)]
        s.cache={}
    def string(s,X,k):
        if (X,k) not in s.cache:
            a,b=s.iv[X]; vals,ind,W=simplex(k,s.n)
            s.cache[X,k]=([a+(b-a)*vals[j][ind[j]] for j in range(k)], W*(b-a)**k)
        return s.cache[X,k]
    def lg(s,key,fx,fy):
        "log|2 sin((x-y)/2)|, stored"
        if key not in s.cache: s.cache[key]=np.log(np.abs(2*np.sin((fx()-fy())/2)))
        return s.cache[key]
    def value(s,types,ktypes,g,mu):
        k=tuple(len(t) for t in types)
        pts=[s.string(X,k[X]) for X in range(3)]
        U=[]
        for X in range(3):
            z,W=pts[X]; ex=np.zeros(len(W)); ph=np.zeros(len(W))
            for j,zj in enumerate(z):
                ph+=zj
                for r,t in enumerate(s.kept):
                    if ktypes[r]==types[X][j]: ex+=g[ktypes[r]]*s.lg(('k',X,k[X],j,r),lambda:zj,lambda:t)
                for l in range(j+1,len(z)):
                    if types[X][l]==types[X][j]: ex+=g[types[X][j]]*s.lg(('u',X,k[X],j,l),lambda:zj,lambda:z[l])
            U.append(W*np.exp(ex+1j*mu*ph))
        B={}
        for X,Y in ((0,1),(0,2),(1,2)):
            E=None
            for j,zj in enumerate(pts[X][0]):
                for l,zl in enumerate(pts[Y][0]):
                    if types[X][j]==types[Y][l]:
                        term=g[types[X][j]]*s.lg(('b',X,k[X],j,Y,k[Y],l),lambda:zj[:,None],lambda:zl[None,:]); E=term if E is None else E+term
            B[X,Y]=None if E is None else np.exp(E)
        c=0
        for r in range(s.N):
            for r2 in range(r+1,s.N):
                if ktypes[r]==ktypes[r2]: c+=g[ktypes[r]]*np.log(abs(2*np.sin((s.kept[r]-s.kept[r2])/2)))
        return np.exp(c+1j*mu*sum(s.kept))*contract(U,B)

# ---------------------------------------------------------------- the coefficient (C)
def qbin(n,k,q):
    if k<0 or k>n: return 0
    row=[1]+[0]*n
    for _ in range(n):
        row=[ (row[j-1] if j else 0)+q**j*row[j] for j in range(n+1)]
    return row[k]

def coefficient(k,kt,i,ip,k2,g,variant=''):
    "formula (C): k=(k_a,k_b) points in I, kt=(c_1,c_2), k2 = number of points of the middle string"
    p=[np.exp(-1j*np.pi*g[0]),np.exp(-1j*np.pi*g[1])]
    if variant in ('inverse','below'): p=[1/x for x in p]
    c1,c2=kt
    A=[p[c] if c==c1 else 1 for c in (0,1)]; B=[p[c] if c==c2 else 1 for c in (0,1)]
    eps=p[c1] if c1==c2 else 1
    def part(c,u,v,w):
        q=p[c]; K=u+v+w
        inv=v*(v-1)//2 if variant!='inversions' else v*(v+1)//2
        qc=1 if variant=='plain multinomial' else q
        return qbin(K,u,qc)*qbin(K-u,v,qc)*q**inv*B[c]**(u+v)*A[c]**(v+w)
    tot=0
    for u in range(k[0]+1):
        for v in range(k[0]-u+1):
            w=k[0]-u-v
            u1,v1,w1=i-u,k2-v,ip-w
            if min(u1,v1,w1)<0 or u1+v1+w1!=k[1]: continue
            tot+=part(0,u,v,w)*part(1,u1,v1,w1)
    return eps*(-1)**k2*tot

def type_words(length,nb):
    for pos in combinations(range(length),nb):
        yield tuple(1 if j in pos else 0 for j in range(length))
def split(word,l):
    out=[];p=0
    for k in l: out.append(word[p:p+k]); p+=k
    return tuple(out)

class RHS:
    """sum over (i,i') and types of coefficient (C) times real integrals.  Real integrals are cached: several variants share them."""
    def __init__(s,cfg,lengths,nb,ktypes,g,mu,n_of):
        th1=cfg.th1(1.0).real
        s.cfg,s.lengths,s.nb,s.kt,s.g,s.mu=cfg,lengths,nb,ktypes,g,mu
        k1,k2,k3=lengths
        s.terms={}
        total=sum(lengths); cache={}
        for i in range(k1+1):
            for ip in range((k1 if cfg.N==2 else k3)+1):
                if cfg.N==2 and i+ip>k1: continue
                L=(k1-i-(ip if cfg.N==2 else 0), k2+i+ip, 0 if cfg.N==2 else k3-ip)
                R=cache.setdefault((L,),Real(th1,cfg.th2,cfg.th3,cfg.N,n_of(L)))
                for word in type_words(total,nb):
                    types=split(word,L)
                    k=(types[1].count(0),types[1].count(1))
                    key=(i,ip,k)
                    s.terms[key]=s.terms.get(key,0)+R.value(types,ktypes,g,mu)
    def value(s,variant=''):
        tot=0; k2=s.lengths[1]
        for (i,ip,k),I in s.terms.items():
            if variant=='omit b in I' and k[1]>0: continue
            c=coefficient(k,s.kt[:2],i,ip,k2,s.g,variant)
            if s.cfg.N==2:
                c*=np.exp((2j if variant=='wrong translation' else -2j)*np.pi*s.mu*ip)
            tot+=c*I
        return tot
