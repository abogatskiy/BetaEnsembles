"""Finite-N test. C beta E with 2q points at beta=2p/q, keep every q-th; against 2p points at beta=2q/p, keep every p-th.
Density of the distance theta between the two kept points, up to a constant; the ratio should not depend on theta."""
import numpy as np, itertools
from scipy.special import roots_jacobi
def simplex(m,b,n):
    """nodes 0<t1<..<tm<1 and weights for prod t_i^b (1-t_i)^b prod |ti-tj|^b, singular factors exact in nested coordinates"""
    # t_m=v_m, t_{m-1}=v_m v_{m-1},...
    grids=[]
    for i in range(1,m+1):                      # v_i scales points 1..i : power = i*b + b*i(i-1)/2 + (i-1)
        e=i*b+b*i*(i-1)/2+(i-1)
        x,w=roots_jacobi(n,b,e); grids.append(((x+1)/2,w/2**(b+e+1)))
    V=np.meshgrid(*[g[0] for g in grids],indexing='ij'); W=1
    for i,g in enumerate(grids): W=W*g[1].reshape([-1 if j==i else 1 for j in range(m)])
    V=[v.ravel() for v in V]; W=np.broadcast_to(W,(n,)*m).ravel()
    t=[None]*m; c=1.
    for i in range(m-1,-1,-1): c=c*V[i]; t[i]=c
    return np.array(t),W,V
def dens(b,m,th,n):
    t,W,V=simplex(m,b,n); a=2*np.pi-th
    def side(L):
        s=lambda x:2*np.abs(np.sin(x/2)); w=W.copy()
        for i in range(m):
            w*=(s(L*t[i])*s(L*(1-t[i])))**b
            w/=(t[i])**b*(1-V[i])**b
            for j in range(i):
                w*=s(L*(t[i]-t[j]))**b/ t[i]**b
        # (t_i-t_j)/t_i = 1-v_j...v_{i-1}; exact factor (1-v)^b only for neighbours, already divided once per i
        return w*L**m
    A=side(th); B=side(a); K=np.ones((A.size,B.size))
    for i in range(m):
        for j in range(m): K*=(2*np.abs(np.sin((th*t[i][:,None]+a*t[j][None,:])/2)))**b
    return (2*np.sin(th/2))**b*(A@K@B)
ths=np.array([.3,.8,1.5,2.3,3.1])
def test(p,q,n1,n2):
    r=np.array([dens(2*p/q,q-1,t,n1)/dens(2*q/p,p-1,t,n2) for t in ths]); print("p/q=%d/%d nodes %d,%d ratio/ratio(3.1):"%(p,q,n1,n2),np.round(r/r[-1],9))
if __name__=="__main__":
    def d1(b,t): return (2*np.sin(t/2))**b
    for p,q,n in((1,2,30),(1,3,16)): 
        r=np.array([dens(2*p/q,q-1,t,n)/d1(2*q/p,t) for t in ths]); print("known case p/q=1/%d"%q,np.round(r/r[-1],9))
    for n in (10,16,24): test(3,2,40,n)
    for n in (10,16,24): test(3,2,40,n) if 0 else None
    r=np.array([dens(3.03,1,t,40)/dens(4/3,2,t,24) for t in ths]); print("control beta=3.03:",np.round(r/r[-1],6))

# --- three kept points (joint law), and further p/q
def arcs(b,m,L,n):
    t,W,V=simplex(m,b,n); s=lambda x:2*np.abs(np.sin(x/2)); w=W.copy()
    for i in range(m):
        w=w*(s(L*t[i])*s(L*(1-t[i]))/(t[i]*(1-V[i])))**b
        for j in range(i): w=w*(s(L*(t[i]-t[j]))/t[i])**b
    return L*t,w*L**m
def dens3(b,m,A,B,n):
    """kept points at 0, A, A+B; m others in each arc"""
    s=lambda x:2*np.abs(np.sin(x/2)); C=2*np.pi-A-B; off=(0,A,A+B); kept=(0,A,A+B)
    P=[]
    for k,L in enumerate((A,B,C)):
        t,w=arcs(b,m,L,n); t=t+off[k]; o=kept[(k+2)%3]
        w=w*np.prod(s(t-o),axis=0)**b; P.append((t,w))
    def K(x,y):
        r=np.ones((x.shape[1],y.shape[1]))
        for i in range(m):
            for j in range(m): r*=s(x[i][:,None]-y[j][None,:])**b
        return r
    (x,wx),(y,wy),(z,wz)=P
    return (s(A)*s(B)*s(A+B))**b*np.einsum('i,ij,jk,ki,j,k->',wx,K(x,y),K(y,z),K(z,x),wy,wz,optimize=True)
if __name__=="__main__":
    print("--- two kept points"); 
    for p,q,n1,n2 in((4,3,16,10),(4,3,24,14),(5,3,20,5),(5,3,24,7),(5,2,40,5),(5,2,40,7),(5,4,10,5)): test(p,q,n1,n2)
    print("--- three kept points, p/q=3/2: ratio / ratio(first)")
    conf=((2*np.pi/3,2*np.pi/3),(1.,1.),(.5,2.5),(1.5,3.),(.3,.6))
    for n1,n2 in((16,6),(24,9),(30,13)):
        r=np.array([dens3(3.,1,A,B,n1)/dens3(4/3,2,A,B,n2) for A,B in conf]); print(n1,n2,np.round(r/r[0],8))
    r=np.array([dens3(3.03,1,A,B,30)/dens3(4/3,2,A,B,13) for A,B in conf]); print("control beta=3.03",np.round(r/r[0],5))
