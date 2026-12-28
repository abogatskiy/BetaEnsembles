"""Phi(t,u;s): Phi_t=Phi_u+2/(pi^2 beta t) sin^2(pi u) Phi_uu, Phi(t,u+1)=s Phi(t,u), Phi(0,u)=1-(1-s)u on [0,1].
Checks for s<0: (1) one change of sign in u per period, (2) U(s) (the zero in u, |s| falling) monotone: zeros in s move right with u,
(3) zeros of Phi(t,0;.): dq/dt>0, from Phi_t=Phi_u at u=0 and from differences in t.  Chebyshev collocation in u, t=e^tau, implicit Euler with Richardson extrapolation."""
import numpy as np
M=48; k=np.arange(M+1); y=np.cos(np.pi*k/M); c=np.ones(M+1); c[[0,-1]]=2; c*=(-1.)**k; X=np.subtract.outer(y,y)
D=np.outer(c,1/c)/(X+np.eye(M+1)); D-=np.diag(D.sum(1)); D*=2; u=(y+1)/2                  # u[0]=1, u[-1]=0
Id=np.eye(M+1)
def evolve(s,beta,T,n):
    t0=1e-6; h=np.log(T[-1]/t0)/n; A=np.diag(2/(np.pi**2*beta)*np.sin(np.pi*u)**2)@D@D; P=1-(1-s)*u; o=[]; lt=np.log(t0); nx=0
    for i in range(1,n+1):
        t=np.exp(lt+i*h); L=Id-h*(t*D+A); L[0]=0; L[0,0]=1; L[0,-1]=-s; r=P.copy(); r[0]=0; P=np.linalg.solve(L,r)
        while nx<len(T) and t>=T[nx]*(1-1e-9): o.append(P.copy()); nx+=1
    return np.array(o)
def field(s,beta,T,n=400): return 2*evolve(s,beta,T,2*n)-evolve(s,beta,T,n)
if __name__=="__main__":
    n=400; T=np.exp(np.log(1e-6)+np.log(2.5/1e-6)*np.arange(n-60,n+1)/n); q=np.linspace(.004,.996,249); S=1-1/q
    for beta in (.7,1.,2.,4.,6.):
        F=np.array([field(s,beta,T,n) for s in S]); g=np.sign(F[:,:,1:-1]); ch=(np.diff(g,axis=2)!=0).sum(2); v=[]; e=[]     # [s,t,u]
        for i,t in enumerate(T):
            f=F[:,i,-1]; fu=F[:,i,:]@D[-1]; up=np.nonzero(f[1:]*f[:-1]<0)[0]
            v+=[(-(fu[j]+fu[j+1])/2/((f[j+1]-f[j])/(q[j+1]-q[j]))) for j in up]                                                  # dq/dt by Phi_t=Phi_u at u=0
            if i:                                                                                                               # against the difference in t
                z=lambda f:np.array([q[j]-f[j]*(q[j+1]-q[j])/(f[j+1]-f[j]) for j in np.nonzero(f[1:]*f[:-1]<0)[0]]); a,b=z(F[:,i-1,-1]),z(f)
                e+=[min(b-x,key=abs)>0 for x in a if len(b) and .05<x<.9]
        U=[]; F=np.array([field(s,beta,T[-1:],1600) for s in S])                          # finer in t: |s| up to 249
        for a in range(len(S)):
            f=F[a,-1]; j=np.nonzero(f[1:]*f[:-1]<=0)[0]; U.append(u[j[0]]-f[j[0]]*(u[j[0]+1]-u[j[0]])/(f[j[0]+1]-f[j[0]]) if len(j) else np.nan)
        w=np.unwrap(2*np.pi*np.array(U)[~np.isnan(U)])
        print(f"beta={beta}: changes of sign in u per period <= {ch.max()}; U(s) increasing: {bool((np.diff(w)>0).all())}; {len(v)} zeros q in (.004,.996), t in [{T[0]:.2f},2.5]: min dq/dt = {min(v):.4f}; next zero in t is larger: {sum(e)}/{len(e)}",flush=True)
