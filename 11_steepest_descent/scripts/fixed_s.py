"""Steepest descent for the operator RH problem of 04_all_beta_rh at fixed s and every beta=2n, in the representation
(Sf)(c)=e^{-2 pi i c}f(c), (Tf)(c)=f(c-n).  Only the jumps are used, not the backward equation.
Outer:  v_c = N(c) ((z-i)/(z+i))^c (1+sum V_k/lam^k),  R_c = K(c) e^{lam z}(i-z)^{-c-1}(-z-i)^{c+n-1}(1+sum W_k/lam^k),
V_k, W_k = constant + poles at +-i.  Near i: y=E1(z)F+E2(z) zeta F'/lam, F=(U(-c,1,zeta), const e^zeta U(1+c,1,-zeta)), E1, E2 analytic;
near -i the same for (v_c, R_{c-n}) with c -> -c.  Matching gives n_k(c)-n_k(c-n)=polynomial, n_k=V_k(inf).
Checks: (1) the amplitude equation N(c)/N(c-n) (2) n_k against the coefficients c_k(kappa,c) from the backward equation, all n and c."""
import sympy as sp, sys, time
from sympy import Poly, I, Rational as Q
c,n=sp.symbols('c n'); ex=lambda e:sp.expand(e)
def shift(e,a): return ex(e.subs(c,c+a)) if e!=0 else sp.Integer(0)
def mul(a,b,L):                                   # Laurent series in t as dicts, powers < L
    o={}
    for i,x in a.items():
        for j,y in b.items():
            if i+j<L and x!=0 and y!=0: o[i+j]=o.get(i+j,0)+x*y
    return {k:ex(v) for k,v in o.items()}
def add(a,b,m=1):
    o=dict(a)
    for k,v in b.items(): o[k]=ex(o.get(k,0)+m*v)
    return o
def power(p,s,L):                                 # (1+t/(2 i s))^p
    o={0:sp.Integer(1)}
    for j in range(1,L): o[j]=ex(o[j-1]*(p-j+1)/(2*I*s)/j)
    return o
def run(K):
    L=K+2; V=[{'0':sp.Integer(1)}]; W=[{'0':sp.Integer(1)}]        # keys '0', (s,j): coefficient of (z-s i)^{-j}
    f=[ex(sp.rf(-c,j)**2*(-1)**j/sp.factorial(j)) for j in range(K+1)]; r=[ex(sp.rf(1+c,j)**2/sp.factorial(j)) for j in range(K+1)]
    # local data at s=+1 in the variable c; at s=-1 in c'=-c, where R has the argument c-n
    d={}
    for s in (1,-1):
        cc=s*c; g=lambda e:ex(e.subs(c,cc))
        al=power(-cc,s,L); h=power(cc+n-1,s,L); d[s]=dict(f=[g(x) for x in f],r=[g(x) for x in r],cc=cc,al=al,ali=power(cc,s,L),h=h,hi=power(-(cc+n-1),s,L),E1=[],E2=[])
    def loc(X,s,sh):                              # expansion of V_k or W_k at z=s i; sh: shift of c
        o={0:shift(X['0'],sh)}
        for key,x in X.items():
            if key=='0': continue
            s2,j=key; x=shift(x,sh)
            if s2==s: o[-j]=ex(o.get(-j,0)+x)
            else:
                p=power(-j,s,L)                   # (t+2 i s)^{-j}
                for q,y in p.items(): o[q]=ex(o.get(q,0)+x*y*(2*I*s)**(-j))
        return o
    out=[]
    for k in range(K+1):
        low={}
        for s in (1,-1):
            a=d[s]; lv,lw={},{}
            for j in range(K+1):
                if 1<=j<=k:
                    lv=add(lv,{p-j:a['f'][j]*x for p,x in a['E1'][k-j].items()}); lw=add(lw,{p-j:a['r'][j]*x for p,x in a['E1'][k-j].items()})
                    lw=add(lw,{p+1-j:a['r'][j]*x for p,x in a['E2'][k-j].items()})
                if j<=k-1:
                    lv=add(lv,{p-j:(a['cc']-j)*a['f'][j]*x for p,x in a['E2'][k-1-j].items()}); lw=add(lw,{p-j:-(1+a['cc']+j)*a['r'][j]*x for p,x in a['E2'][k-1-j].items()})
            low[s]=(lv,lw)
        if k:
            Vk,Wk={'0':sp.Integer(0)},{'0':sp.Integer(0)}
            for s in (1,-1):
                a=d[s]; pv=mul(a['ali'],low[s][0],0); pw=mul(a['hi'],low[s][1],0)
                for q,x in pv.items(): Vk[s,-q]=x
                for q,x in pw.items(): Wk[s,-q]=x if s==1 else shift(x,n)   # R_{c-n} -> R_c
            res={}
            for s in (1,-1):                      # value at t=0 of (h W_k-low) - (alpha V_k-low), without the unknown constants
                a=d[s]; A=add(mul(a['al'],loc(Vk,s,0),1),low[s][0],-1); B=add(mul(a['h'],loc(Wk,s,0 if s==1 else -n),1),low[s][1],-1)
                assert all(x==0 for p,x in list(A.items())+list(B.items()) if p<0); res[s]=ex(A.get(0,0)-B.get(0,0))
            # W0(c)=V0(c)+res[1](c),  W0(c-n)=V0(c)+res[-1](c)
            rhs=ex(shift(res[1],-n)-res[-1]); P=Poly(rhs,c); m=P.degree()+1; u=sp.symbols('u1:%d'%(m+1)); an=sum(u[i]*c**(i+1) for i in range(m))
            sol=sp.solve(Poly(ex(an-shift(an,-n)-rhs),c).coeffs(),u,dict=True)[0]
            Vk['0']=ex(sp.simplify(an.subs(sol))); Wk['0']=ex(Vk['0']+res[1]); V.append(Vk); W.append(Wk); out.append(Vk['0'])
        for s in (1,-1):
            a=d[s]; E1=add(mul(a['al'],loc(V[k],s,0),L),low[s][0],-1); B=add(add(mul(a['h'],loc(W[k],s,0 if s==1 else -n),L),low[s][1],-1),E1,-1)
            assert ex(sp.together(B.get(0,0)))==0
            a['E1'].append({p:x for p,x in E1.items() if p>=0 and x!=0}); a['E2'].append({p-1:x for p,x in B.items() if p>=1 and x!=0})
    return out
def known(K):                                     # c_k(kappa,c) from the backward equation (recursion of 05_large_x)
    kap=2/n; v={0:sp.Integer(1)}; out=[]
    for i in range(K):
        g=lambda m:v.get(m,0); de=lambda m:-(m-c)**2; nv={}
        for m in range(-i-1,i+2):
            if m: nv[m]=ex((-(kap*c*c+i)*g(m)-kap*(de(m)*g(m)-(de(m-1)*g(m-1)+de(m+1)*g(m+1))/2))/(I*m))
        nv[0]=ex(kap*(de(1)*nv[1]+de(-1)*nv[-1])/2/(i+1)); v=nv; out.append(ex(sum(v.values())))
    return out
if __name__=="__main__":
    import mpmath as mp
    K=int(sys.argv[1]) if len(sys.argv)>1 else 3
    # amplitude: N(c)/N(c-n)=(Gamma(1+c-n)/Gamma(1-c))^2 e^{-2 i lam}(2 lam)^{2n-4c}, against C_beta(c)^2 e^{-i c sig} sig^{-2c^2/n}, sig=2 lam/n
    mp.mp.dps=20
    for nn in (mp.sqrt(2),mp.mpf(2)/3,mp.mpf(3)):
        cc=mp.mpc('.31','.2'); lam=mp.mpf(7); G=mp.gamma; sig=2*lam/nn
        lC=lambda x:(lambda N:2*x*x/nn/1*mp.log(N)/2+sum(2*mp.loggamma(1+nn*j)-mp.loggamma(1+nn*j+x)-mp.loggamma(1+nn*j-x) for j in range(N)))
        def LC(x): a,b,d_=(lC(x)(M) for M in (400,800,1600)); a,b=2*b-a,2*d_-b; return (4*b-a)/3
        N=lambda x:mp.exp(2*LC(x)-1j*x*sig-2*x*x/nn*mp.log(sig))
        print("n=%s: amplitude equation, ratio of the sides -1 = %s"%(mp.nstr(nn,6),mp.nstr(N(cc)/N(cc-nn)/((G(1+cc-nn)/G(1-cc))**2*mp.exp(-2j*lam)*(2*lam)**(2*nn-4*cc))-1,3)))
    t=time.time(); a=run(K); b=known(K)
    for k in range(K): print("order %d: V_k(inf)*(2/n)^k - c_k ="%(k+1),sp.simplify(a[k]*(2/n)**(k+1)-b[k]),"  (%.0fs)"%(time.time()-t),flush=True)
    print("c_1 =",sp.factor(b[0]))
