"""Exact (Gaussian-rational) check of the formal shift identity
  f_n(b,t) = sum_k r_k t^{2k^2} f_{n+1}(b+k,t/m) f_m((b-kn)/(n+1),t),  r_k = n^{-2k^2} P_k(n,b)^2  (r_{-k}(b)=r_k(-b)),
to order t^ORD, for rational n and Gaussian-rational b.  f_n(b,t)=sum_i c_i(2/n,b) t^i, c_i by the recursion for v_i.
Zero residual is exact, not a floating point statement.  Controls: drop the terms k=+-1; replace r_k by 1; replace P_k by P_k(n,-b) for k>0 (n != 1)."""
from fractions import Fraction as Fr
import sys, time
class G:
    __slots__=('a','b')
    def __init__(s,a=0,b=0): s.a=Fr(a); s.b=Fr(b)
    def __add__(s,o): o=o if isinstance(o,G) else G(o); return G(s.a+o.a,s.b+o.b)
    __radd__=__add__
    def __sub__(s,o): o=o if isinstance(o,G) else G(o); return G(s.a-o.a,s.b-o.b)
    def __rsub__(s,o): return G(o)-s
    def __neg__(s): return G(-s.a,-s.b)
    def __mul__(s,o): o=o if isinstance(o,G) else G(o); return G(s.a*o.a-s.b*o.b,s.a*o.b+s.b*o.a)
    __rmul__=__mul__
    def inv(s): d=s.a*s.a+s.b*s.b; return G(s.a/d,-s.b/d)
    def __truediv__(s,o): o=o if isinstance(o,G) else G(o); return s*o.inv()
    def iszero(s): return s.a==0 and s.b==0
    def __repr__(s): return '(%s+%si)'%(s.a,s.b)
I=G(0,1)
def coeffs(a,b,K):
    """c_0..c_K of f(b,t); a=2/n (kappa), b Gaussian rational."""
    v={0:G(1)}; out=[G(1)]
    def rhs(v,i):
        g={}
        for j,c in v.items():
            d=a*(G(j)-b)*(G(j)-b)*c
            for k,w in ((0,1),(1,Fr(-1,2)),(-1,Fr(-1,2))): g[j+k]=g.get(j+k,G(0))+d*w
            g[j]=g.get(j,G(0))-(a*b*b+i)*c
        return g
    for i in range(K):
        g=rhs(v,i); assert g.get(0,G(0)).iszero(), 'solvability'
        nv={j:c/(I*j) for j,c in g.items() if j}
        nv[0]=rhs(nv,i+1).get(0,G(0))/(i+1); v=nv
        s=G(0)
        for c in v.values(): s=s+c
        out.append(s)
    return out
def mulser(A,B,K):
    C=[G(0)]*(K+1)
    for i,x in enumerate(A):
        if i>K: break
        for j,y in enumerate(B):
            if i+j>K: break
            C[i+j]=C[i+j]+x*y
    return C
def P(k,n,b):
    out=G(1)
    for i in range(k):
        for l in range(i): out=out*(b+1+l-(i-l)*n)
        for l in range(i+1): out=out*(l*(n+1)-b-i)
    return out
def rk(k,n,b,flip=False):
    if k==0: return G(1)
    if k<0: return rk(-k,n,-b,flip)
    return (P(k,n,-b if flip else b)*P(k,n,-b if flip else b))*Fr(1,1)/ (Fr(n)**(2*k*k))
def check(n,b,ORD,mode='full'):
    n=Fr(n); N=n+1; m=n/N; lhs=coeffs(2/n,b,ORD); res=[-x for x in lhs]; k=0
    while 2*k*k<=ORD:
        for kk in {k,-k}:
            if mode=='drop1' and abs(kk)==1: continue
            K=ORD-2*kk*kk; A=coeffs(2/N,b+kk,K); A=[x*(1/m)**i for i,x in enumerate(A)]
            B=coeffs(2/m,(b-kk*n)/N,K); prod=mulser(A,B,K)
            r=G(1) if mode=='r1' else rk(kk,n,b,flip=(mode=='flip' and kk>0))
            for i,x in enumerate(prod): res[2*kk*kk+i]=res[2*kk*kk+i]+r*x
        k+=1
    return res
if __name__=='__main__':
    ORD=int(sys.argv[1]) if len(sys.argv)>1 else 14
    cases=[(Fr(1),G(Fr(3,10))),(Fr(1,2),G(Fr(1,5),Fr(3,20))),(Fr(2,3),G(Fr(-7,10),Fr(2,5))),(Fr(7,3),G(0,Fr(1,3))),(Fr(5,4),G(Fr(2,7),Fr(-1,3)))]
    for n,b in cases:
        t=time.time(); r=check(n,b,ORD); z=all(x.iszero() for x in r)
        print('n=%s b=%s order<=%d: all %d coefficients of the residual are exactly zero: %s  (%.1fs)'%(n,b,ORD,ORD+1,z,time.time()-t),flush=True)
        for mode in ('drop1','r1','flip'):
            if mode=='flip' and n==1: continue
            rc=check(n,b,ORD,mode); nz=[i for i,x in enumerate(rc) if not x.iszero()]
            print('    control %-6s first nonzero residual coefficient at order %s'%(mode,nz[0] if nz else None),flush=True)
