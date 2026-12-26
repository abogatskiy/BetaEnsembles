"""Identities of continuation.tex, Lemma 1 and eq. (E), in random q-dimensional representations of T s = w s T, w = e^{2 pi i p/q}.
Continuations act on (v,R): rows of 2q x 2q matrices U (above i), D (below -i). Control: w replaced by 1/w."""
import numpy as np
rng=np.random.default_rng(3); inv=np.linalg.inv
def check(p,q,flip=False):
    w=np.exp(2j*np.pi*p/q); z=lambda:np.exp(.3*rng.normal()+2j*np.pi*rng.random()); I=np.eye(q); O=0*I
    s=z()*np.diag(w**np.arange(q)); T=.7*z()*np.roll(I,1,axis=1)          # (Tx)_k = f x_{k+1}
    assert np.allclose(T@s,w*s@T); si=inv(s); g=(I-s)@(I-s)
    U=np.block([[si,-si@g],[si,2*I-si]]); d=np.block([[I,O],[O,T]]); D=inv(d)@U@d
    v=np.hstack([I,O]); R=np.hstack([O,I]); Z=g@T; N=si@(I-Z); Ni=inv(N); W=1/w if flip else w
    v1=v@D; R1=R@inv(U); R2=-R1; up,dn=inv(D),inv(U)                     # new continuations
    a1=inv(I-N)@inv(I-N); Tn=inv(a1@(W*Z)); Rt=inv(Tn)@R2; al=(I-N)@(I-N)@Ni
    e=lambda A,B:np.abs(A-B).max()/np.abs(B).max()
    r=dict(NR=e(v1+R1,N@R),weyl=e(Tn@N,w*N@Tn),v_up=e(v1@up,Ni@v1-al@Rt),v_dn=e(v1@dn,Ni@v1-al@Tn@Rt),
      R_up=e(Rt@up,Ni@v1+(2*I-Ni)@Rt),R_dn=e((Tn@Rt)@dn,Ni@v1+(2*I-Ni)@Tn@Rt))
    X=(R1@inv(up))@inv(np.vstack([v1,R1])); r['E']=e(X[:,q:],Ni/W)
    Zq=np.linalg.matrix_power(Z,q)[0,0]; sq=np.linalg.matrix_power(s,q)[0,0]; Fq=np.linalg.matrix_power(Tn,q)[0,0]
    r['s_q']=e(np.linalg.matrix_power(N,q),(1-Zq)/sq*I); r['F_q']=abs(Fq/((1-(1-Zq)/sq)**2/Zq)-1)
    return r
for p,q in((1,1),(2,1),(1,2),(3,2),(2,3),(4,3),(3,4),(2,5),(5,6),(5,7)):
    r=check(p,q); print(f'{p}/{q}: max residual {max(r.values()):.1e}'); 
c=check(2,5,True); print('control 1/w:',{k:f'{x:.1e}' for k,x in c.items()})
