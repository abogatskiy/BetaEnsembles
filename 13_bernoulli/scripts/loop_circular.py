"""Circular loop equation, n=beta/2, k=nN/2.  Points e^{i t_j}, f=s on the arc (0,theta), 1 elsewhere,
  g(phi,theta) = int prod_j f(t_j) sin(t_j/2)^n sin((t_j-phi)/2)^(-n) prod |e^{it_i}-e^{it_j}|^beta dt   (phi complex):
  g_theta = -(2/n) sin(phi/2) sin((theta-phi)/2)/sin(theta/2) (g_phiphi + k^2 g).
Bulk limit theta=sigma/N, phi=4 kappa/(beta N), lambda=beta sigma/4:  n g_lambda = -(kappa(lambda-kappa)/lambda)(g_kk+g),
which is the equation of the Laplace density of d_z u, u the solution of n u_lambda = -w u_z + (w u_z)_z/lambda.
Endpoint phi->0: g/(phase) -> F.  Endpoint phi->theta from above/below: g_+(s) = const g_-(s omega^{-+1})."""
import numpy as np
def nodes(a,b,m):
    x,w=np.polynomial.legendre.leggauss(m); r=(x+1)/2; T=r**5*(126-420*r+540*r**2-315*r**3+70*r**4); d=630*r**4*(1-r)**4
    return a+(b-a)*T,(b-a)*d*w/2
def g(ph,th,s,n,N,m=220):
    A=nodes(0,th,m); B=nodes(th,2*np.pi,m); t=np.r_[A[0],B[0]]; W=np.r_[s*A[1],B[1]]*abs(np.sin(t/2))**n*np.sin((t-ph)/2+0j)**(-n)
    return W.sum() if N==1 else W@(2*abs(np.sin((t[:,None]-t)/2)))**(2*n)@W
if __name__=="__main__":
    e=2e-3
    for n in (.5,1.35,3.):
        for N in (1,2):
            ph,th,s=.7+.8j,1.9,-.6; f=lambda p,t:g(p,t,s,n,N); k=n*N/2; d2=lambda h:(f(ph+h,th)-2*f(ph,th)+f(ph-h,th))/h**2; d1=lambda h:(f(ph,th+h)-f(ph,th-h))/2/h
            r=lambda D:(4*D(e)-D(2*e))/3; R=-(2/n)*np.sin(ph/2)*np.sin((th-ph)/2)/np.sin(th/2)*(r(d2)+k*k*f(ph,th)); L=r(d1); print(f"n={n} N={N} left/right-1 = {abs(L/R-1):.1e}")
    n,th=.35,1.9; om=np.exp(2j*np.pi*n)
    for N in (1,2):
        G=lambda p,s:g(p,th,s,n,N,400)
        F=lambda s:(lambda A,B:(lambda t,W:W.sum() if N==1 else W@(2*abs(np.sin((t[:,None]-t)/2)))**(2*n)@W)(np.r_[A[0],B[0]],np.r_[s*A[1],B[1]]))(nodes(0,th,400),nodes(th,2*np.pi,400))
        r=[G(1e-7j,s)/F(s) for s in (.3,-.8)]; q=[G(th+1e-7j,om**j*.3)/G(th-1e-7j,.3) for j in (1,-1,0)]; q2=[G(th+1e-7j,om**j*-.8)/G(th-1e-7j,-.8) for j in (1,-1,0)]
        print(f"N={N} g(0)/F at two s: {np.round(r,4)}; g_+(omega^j s)/g_-(s), j=1,-1,0: s=.3 {np.round(q,4)}, s=-.8 {np.round(q2,4)}")
