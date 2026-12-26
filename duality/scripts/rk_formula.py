"""Test of the closed form r_k(n,b) = n^{-2k^2} P_k(n,b)^2 (k>=1), r_{-k}(n,b)=r_k(n,-b), against the definition
r_k = m^{-2(b+k)^2/(n+1)} C_{n+1}(b+k)^2 C_m((b-kn)/(n+1))^2 / C_n(b)^2, with C from the regularized Gamma product .
Controls (each must fail): prefactor (n+1)^{-2k^2} instead of n^{-2k^2}; for k=-2 the same polynomial with b instead of -b."""
import mpmath as mp
def lnC(n,b):
    f=lambda j:2*mp.loggamma(1+n*j)-mp.loggamma(1+n*j+b)-mp.loggamma(1+n*j-b)+b*b/(n*(j+1))
    return -mp.euler*b*b/n+mp.nsum(f,[0,mp.inf],method='r+s')
def ratio(n,b,k):
    m=n/(n+1)
    return m**(-2*(b+k)**2/(n+1))*mp.exp(2*(lnC(n+1,b+k)+lnC(m,(b-k*n)/(n+1))-lnC(n,b)))
mp.mp.dps=30
def P(k,n,b):
    out=mp.mpf(1)
    for i in range(k):
        for l in range(i): out*=(b+1+l-(i-l)*n)
        for l in range(i+1): out*=(l*(n+1)-b-i)
    return out
def rclosed(k,n,b,pref=None):
    if k==0: return mp.mpf(1)
    if k<0: return rclosed(-k,n,-b,pref)
    return (n if pref is None else pref(n))**(-2*k*k)*P(k,n,b)**2
worst=0; c1=mp.inf; c2=mp.inf
for n in (mp.mpf(1),mp.mpf(1)/2,mp.mpf(2)/3,mp.sqrt(2),mp.mpf(7)/3):
    for b in (mp.mpf('.3'),mp.mpc('.2','.15'),mp.mpc('-.7','.4')):
        for k in range(-3,4):
            r=ratio(n,b,k); worst=max(worst,abs(rclosed(k,n,b)/r-1))
            if k: c1=min(c1,abs(rclosed(k,n,b,lambda n:n+1)/r-1))
            if k==-2 and n!=1: c2=min(c2,abs((n**-8)*P(2,n,b)**2/r-1))
print('closed form vs definition: k=-3..3, 5 values of n (1,1/2,2/3,sqrt2,7/3), 3 values of b: max relative error %s'%mp.nstr(worst,3))
print('controls: smallest error with (n+1)^{-2k^2}: %s ; smallest error for k=-2, n != 1, with b not flipped: %s'%(mp.nstr(c1,3),mp.nstr(c2,3)))
