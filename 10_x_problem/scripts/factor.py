"""Factorization  Xi = A * prod_{N>=0} D^N b D^-N,  Im u<0, both towers (matrices on u+i h, upper triangular):
 tower 1  (h=1,   w=e^{2 pi i n}):  A=e(w t)^2, b=e(Z')e(Z)^2 e(wZ)^2, Z=-W^{-1}t, Z'=W^{-1}t^2, W=e^{2 pi i n u}
 tower 1/n(h=1/n, w1=e^{2 pi i/n}): A=e(t)^2,   b=e(Z')e(w1 Z)^2 e(Z)^2, Z=-W1^{-1}t, Z'=W1^{-1}t^2,  W1=w1 e^{2 pi i u}
t=shift by +h, e(X)=sum X^k/(w;w)_k, D=e^{i pi E_u}.  Xi from the recursions (1.3) of 09_small_x."""
import mpmath as mp
mp.mp.dps=60
def test(n,u,m=9,NN=60):
    for dual in (0,1):
        h=1/n if dual else mp.mpf(1); q=mp.expjpi(2/n if dual else 2*n); us=[u+i*h for i in range(m)]
        W=[q*mp.expjpi(2*v) if dual else mp.expjpi(2*n*v) for v in us]; Ev=[v+n*v*(v-1) for v in us]
        mat=lambda f,d:mp.matrix([[f(i) if j==i+d else 0 for j in range(m)] for i in range(m)])
        t=mat(lambda i:1,1); eye=mp.eye(m)
        def e(X):
            s,p=eye.copy(),eye.copy()
            for k in range(1,m): p=p*X/(1-q**k); s+=p
            return s
        Z=mat(lambda i:-1/W[i],1); Z2=mat(lambda i:1/W[i],2)
        A=e(t if dual else q*t)**2; b=e(Z2)*(e(q*Z)**2*e(Z)**2 if dual else e(Z)**2*e(q*Z)**2)
        X=eye.copy()
        for N in range(NN-1,-1,-1):
            X=mp.matrix([[b[i,j]*mp.expjpi(N*(Ev[i]-Ev[j])) for j in range(m)] for i in range(m)])*X
        # Xi
        Xi=eye.copy()
        for i in range(m):
            col={}
            def a(j,i):
                if j<0: return 0
                if j==0: return 1
                if (j,i) in col: return col[j,i]
                O=W[i]
                if dual: r=2*(1-1/O)*(q-O)*a(j-1,i+1)+(q-O)*(1-O)/O*a(j-2,i+2)
                else: r=2*(1-1/O)*(1-q*O)*a(j-1,i+1)+(1-q*O)*(1-q*q*O)/(q*O)*a(j-2,i+2)
                col[j,i]=r/((q**j-1)*(O-q**(1-j)/O)); return col[j,i]
            for j in range(1,m-i): Xi[i,i+j]=a(j,i)
        R=A*X-Xi; print("n=%s tower %d: max relative difference"%(mp.nstr(n,5),dual),mp.nstr(max(abs(R[i,j]/Xi[i,j]) for i in range(m) for j in range(i,m)),3))
        d=mp.inverse(A)*Xi; print("   entries of A^{-1}Xi times |W|^{j/2}:",*(mp.nstr(abs(d[0,j])*abs(W[0])**(mp.mpf(j)/2),3) for j in range(m)))
if __name__=="__main__":
    test(1/mp.sqrt(2),mp.mpc('.37','-1.3')); test(mp.sqrt(3),mp.mpc('-.61','-.9'))
