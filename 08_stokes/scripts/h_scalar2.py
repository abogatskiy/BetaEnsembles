"""As h_scalar.py, with parameters where the shift-by-p term is large, and the first coefficient of a possible scalar:
h_1 = (M-S)(c)/M(c-p; e^{i(pi-d)}r) (up to j >= 2). The c in each group have the same s^q. Control: S with the m = p coefficient scaled by 1.01."""
import h_scalar as H; from h_scalar import *
La.DPS=170; H.r0=mp.mpf(3); H.d=mp.mpf('0.7'); H.e=mp.mpf('0.42')
def go(pool,n0,cs,mmax,L):
    n=mp.mpf(n0.numerator)/n0.denominator; p=n0.numerator
    ms=sorted({Fraction(j)+l*n0 for j in range(20) for l in range(40) if j+l*n0<=mmax})
    jobs=[(n0,-(c-mp.mpf(m.numerator)/m.denominator+rho*mp.expjpi(mp.mpf(2*k)/K)),False,L) for c in cs for m in ms for k in range(K)]
    A=pool.map(mode,jobs+[(n0,c-j*p,True,L) for c in cs for j in(0,1)],chunksize=2); i=0; R=A[len(jobs):]
    for a,c in enumerate(cs):
        T={};D=0
        for m in ms:
            f=[]
            for k in range(K):
                cp=-jobs[i][1]; f.append(mp.exp(-2j*mp.pi*cp*cp/n)*A[i]); i+=1
            B,_=limit_coeffs(c,n0,m)
            t=[B[r]*mp.factorial(r)/rho**r*mp.fsum(f[k]*mp.expjpi(-mp.mpf(2*k*r)/K) for k in range(K))/K for r in range(len(B))]
            T[m]=mp.fsum(t)
            if m==p: D=mp.fsum(t[1:])
        l,lp=R[2*a],R[2*a+1]; S=mp.fsum(T.values()); N=lambda z:mp.nstr(abs(z),3)
        print(f'n={n0} L={L} c={mp.nstr(c,4)}: rel.diff {N((l-S)/l)} | h_1 {N((l-S)/lp)} | term m=p {N(T[p]/l)} | control: no log term at m=p {N((l-S+D)/l)}, m=p scaled by 1.01 {N((l-S-T[p]/100)/l)} | last m {N(T[ms[-1]]/l)}',flush=True)
if __name__=='__main__':
    with Pool(9) as pool:
        for L in (50,80):
            go(pool,Fraction(2),[mp.mpc(x,'0.07') for x in('2.31','1.31','3.31')],8,L)
            go(pool,Fraction(2,3),[mp.mpc('2.31','0.07')-mp.mpf(j)/3 for j in range(3)],6,L)
