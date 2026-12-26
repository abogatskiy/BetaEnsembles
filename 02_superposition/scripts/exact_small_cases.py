"""Arc-count probabilities of the circular beta ensemble to high precision, and the thinned superposition at small N.
P(k points in [0,phi]) = combination of the n+1 solutions of the (n+1)x(n+1) Fuchsian system for Selberg-type integrals
  x(x-1)J_p' = (A_p x+B_p)J_p + D_p x(x-1) J_{p-1} - (n-p)E_p J_{p+1},  x=e^{i phi}, tau=beta/2,
  A_p=(n-p)(1-tau(n-1)+2tau(n-p-1)), B_p=-(n-p)(tau(n-p-1)-tau(n-1)), D_p=p(tau(n-p)+1), E_p=1+tau(n-1-p),
with exponents e_j=j+tau j(j-1) at phi=0.  P_k contains only e_j, j>=k at phi=0 and j>=n-k at phi=2pi; this and the Morris/Selberg leading
constant fix it.  If two exponents differ by an integer and a logarithm occurs, beta/2 is shifted by 1e-30 (error about 1e-30).  Tests of the method: sum P_k=1 and the mean (not imposed), beta=2 Toeplitz determinants, n=2 direct quadrature.
Then: m-thinning of C(2/m)E_{mN-M} u C(2(m-1)/m)E_M against C(2(m-1))E_N.  Expected: equality iff |M-N|<=1 (theorem covers 'if')."""
import sys
from functools import lru_cache
from mpmath import mp, mpf, mpc, gamma, pi, sin, expj, matrix, lu_solve, factorial, binomial, quad, sqrt
mp.dps=70; ORD=230; EPS=mpf(10)**-30
PH=[mpf('.5'),mpf('.75'),mpf('1.1'),mpf('1.6'),mpf('2.15'),mpf('2.7'),+pi]; T=[0,2,4,6]   # centers; T: test angles among them
def frob(n,tau):
    A=[(n-p)*(1-tau*(n-1)+2*tau*(n-p-1)) for p in range(n+1)]; B=[-(n-p)*(tau*(n-p-1)-tau*(n-1)) for p in range(n+1)]
    D=[p*(tau*(n-p)+1) for p in range(n+1)]; E=[(n-p)*(1+tau*(n-1-p)) for p in range(n+1)]; R=range(n+1)
    e=lambda j: j+tau*j*(j-1)
    out=[]
    def series(c,v0,ex):    # local series at c; ex=None: regular point
        q0,q1=c*(c-1),2*c-1; V=[v0]
        z=[mpf(0)]*(n+1)
        for k in range(1 if ex is not None else 0,ORD):
            a=V[k-1] if k>=1 else z; b=V[k-2] if k>=2 else z
            if ex is None:
                w=V[k]; V.append([((A[p]*c+B[p]-q1*k)*w[p]+(D[p]*q0*w[p-1] if p else 0)-(E[p]*w[p+1] if p<n else 0)
                    +(A[p]-(k-1))*a[p]+(D[p]*q1*a[p-1] if p else 0)+(D[p]*b[p-1] if p else 0))/((k+1)*q0) for p in R])
            else:
                r=[(A[p]-(ex+k-1))*a[p]+(D[p]*a[p-1]+D[p]*b[p-1] if p else 0) for p in R]; v=[0]*(n+1)
                for p in reversed(R):
                    s=r[p]-(E[p]*v[p+1] if p<n else 0); d=ex+k-e(n-p)
                    if abs(d)<mpf(10)**-40: 
                        if abs(s)>mpf(10)**-35*(1+max(map(abs,r))): raise ArithmeticError('logarithm')
                        v[p]=mpf(0)
                    else: v[p]=s/d
                V.append(v)
        return V
    ev=lambda V,h:[sum_(V,p,h) for p in R]
    def sum_(V,p,h):
        s=mpc(0)
        for v in reversed(V): s=s*h+v[p]
        return s
    for j in R:
        v=[mpf(0)]*(n+1); v[n-j]=mpf(1)
        for p in range(n-j-1,-1,-1): v[p]=-E[p]*v[p+1]/(e(j)-e(n-p))
        V=series(mpf(1),[t/v[0] for t in v],e(j)); f=PH[0]; x=expj(f)
        J=[t*(2*sin(f/2))**e(j)*expj(e(j)*f/2) for t in ev(V,x-1)]; val=[J[0]]
        for g in PH[1:]:
            V=series(x,J,None); y=expj(g); J=ev(V,y-x); x=y; val.append(J[0])
        c=[v[0] for v in series(x,J,None)][:n+3]; der=[]     # derivatives in phi at pi: (i x d/dx)^k
        for k in range(n+1):
            der.append(c[0].real); c=[1j*(x*(i+1)*c[i+1]+i*c[i]) for i in range(len(c)-1)]
        out.append(([v.real for v in val],der,max(abs(v.imag) for v in val)))
    return out
def lead(n,tau,j):     # P_j ~ lead*phi^{e_j}
    P=lambda k:[gamma(1+l*tau) for l in range(k)]
    pr=lambda L:mp.fprod(L)
    Z=lambda k:(2*pi)**k*gamma(1+k*tau)/gamma(1+tau)**k
    M=pr(gamma(1+l*tau)*gamma(1+2*j*tau+l*tau)/gamma(1+j*tau+l*tau)**2 for l in range(n-j))
    I=pr(gamma(1+l*tau)**2*gamma(1+(l+1)*tau)/gamma(2+(j+l-1)*tau)/gamma(1+tau) for l in range(j))
    return binomial(n,j)*Z(n-j)/Z(n)*M*I
@lru_cache(None)
def probs(n,beta):     # list over test angles of [P_0..P_n]
    if n==0: return [[mpf(1)] for _ in T],mpf(0)
    tau=beta/2
    try: W=frob(n,tau)
    except ArithmeticError: tau+=EPS; W=frob(n,tau); print(f'   (n={n}, beta={mp.nstr(beta,4)}: logarithmic case, beta/2 shifted by {mp.nstr(EPS,1)})',flush=True)
    C={}
    for k in range(n+1):       # sum_{j>=k} C_kj w_j(phi) - sum_{j>=n-k} C'_j w_j(2pi-phi)=0, C_kk known
        cols=[(j,1) for j in range(k+1,n+1)]+[(j,-1) for j in range(n-k,n+1)]
        L=lead(n,tau,k); S=matrix(n+1,n+1); r=matrix(n+1,1)
        for i in range(n+1):
            for q,(j,s) in enumerate(cols): S[i,q]=W[j][1][i]*(1 if s==1 else -(-1)**i)
            r[i]=-L*W[k][1][i]
        sc=[max(abs(S[i,q]) for i in range(n+1)) for q in range(n+1)]
        for q in range(n+1):
            for i in range(n+1): S[i,q]/=sc[q]
        a=lu_solve(S,r); C[k]={k:L}; C[k].update({cols[q][0]:a[q]/sc[q] for q in range(n-k)})
    P=[[sum(C[k][j]*W[j][0][t] for j in C[k]) for k in range(n+1)] for t in T]
    chk=max(max(abs(sum(p)-1),abs(sum(k*q for k,q in enumerate(p))-n*PH[t]/(2*pi))) for p,t in zip(P,T))
    return P,chk
def thin(m,pa,pb,N):
    u=[mpf(0)]*(len(pa)+len(pb)-1)
    for i,a in enumerate(pa):
        for j,b in enumerate(pb): u[i+j]+=a*b
    r=[mpf(0)]*(N+2)
    for k,a in enumerate(u): q,s=divmod(k,m); r[q]+=a*(1-mpf(s)/m); r[q+1]+=a*s/m
    return r[:N+1]
def dist(m,N,M,bA,bB,bT):
    a,b,t=probs(m*N-M,bA),probs(M,bB),probs(N,bT)
    return max(abs(x-y) for i in range(len(T)) for x,y in zip(thin(m,a[0][i],b[0][i],N),t[0][i])),max(a[1],b[1],t[1])
if __name__=='__main__':
    s=lambda x:mp.nstr(x,2)
    # method tests
    P,_=probs(3,mpf(2)); err=0
    for p,t in zip(P,T):
        f=PH[t]; K=lambda d:f/(2*pi) if d==0 else sin(d*f/2)/(pi*d)
        for z in (mpf(0),mpf('.4')): err=max(err,abs(mp.det(mp.eye(3)+matrix([[-(1-z)*K(i-j) for j in range(3)] for i in range(3)]))-sum(q*z**k for k,q in enumerate(p))))
    print('beta=2, n=3 against Toeplitz determinant:',s(err))
    b=mpf(2)/3; P,_=probs(2,b); Z=quad(lambda u:(2*sin(u/2))**b,[0,pi,2*pi])*2*pi
    print('beta=2/3, n=2 against quadrature:',s(max(abs(2*quad(lambda u:(PH[t]-u)*(2*sin(u/2))**b,[0,PH[t]])/Z-p[2]) for p,t in zip(P,T))))
    b=mpf(4); P,_=probs(2,b); Z=quad(lambda u:(2*sin(u/2))**b,[0,pi,2*pi])*2*pi
    print('beta=4, n=2 against quadrature:',s(max(abs(2*quad(lambda u:(PH[t]-u)*(2*sin(u/2))**b,[0,PH[t]])/Z-p[2]) for p,t in zip(P,T))),flush=True)
    for m,N in [(2,2),(2,3),(3,2),(3,3),(4,2),(3,4),(4,3)]:
        bA,bB,bT=mpf(2)/m,mpf(2*(m-1))/m,mpf(2*(m-1)); L=f'm={m} N={N}:'
        d,c=dist(m,N,N,bA,bB,bT); L+=f' M=N {s(d)} (sum/mean check {s(c)})'
        for k in (-1,1,-2,2):
            M=N+k
            if M>=0 and m*N-M>=0: L+=f'; M=N{k:+d} {s(dist(m,N,M,bA,bB,bT)[0])}'
        L+=f'; control beta_B+1/4 {s(dist(m,N,N,bA,bB+mpf(1)/4,bT)[0])}'
        if m>2: L+=f'; decimation C(2/(m-1))E_(m-1)N by m-1 {s(dist(m-1,N,0,mpf(2)/(m-1),mpf(1),bT)[0])}'
        print(L,flush=True)
