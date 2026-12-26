"""F_beta(x;s) = E s^X from the backward equation (8th order in y = ln tan(alpha/4), two-stage Gauss in time)."""
import numpy as np
from scipy.linalg import get_lapack_funcs

def _time_intervals(start, stop, step):
    """Steps in ln sigma: uniform at first, then uniform in sigma once sigma > 1."""
    fine = np.linspace(start, stop, 20001)
    clock = fine + np.exp(fine)
    count = max(1, int(np.ceil((clock[-1] - clock[0]) / step)))
    times = np.interp(np.linspace(clock[0], clock[-1], count + 1), clock, fine)
    return zip(times[:-1], times[1:])

D1=np.array([1/280,-4/105,1/5,-4/5,0,4/5,-1/5,4/105,-1/280]); D2=np.array([-1/560,8/315,-1/5,8/5,-205/72,8/5,-1/5,8/315,-1/560])
R3=np.sqrt(3)/6; A=((.25,.25-R3),(.25+R3,.25)); NODES=(.5-R3,.5+R3)

def generating_function(x,s,beta,step=.02,time_step=.02,start=1e-13):
    x=np.atleast_1d(np.asarray(x,float)); reach=-np.log(start)+6; n=2*int(np.ceil(reach/step))+1
    y=np.linspace(-reach,reach,n); hy=y[1]-y[0]; dt=complex if np.iscomplexobj(s) or np.iscomplexobj(beta) else float
    # rows of the operators as (n,9) arrays, column i+j-4, clipped ends folded into the end columns
    dif=(2/beta)*(D2/hy**2+np.tanh(y)[:,None]*D1/hy); dri=(.5*np.cosh(y))[:,None]*D1/hy
    for M in(dif,dri):
        for i in range(4):
            c=4-i; M[i,c]+=M[i,:c].sum(); M[i,:c]=0
            r=n-1-i; c=4+i; M[r,c]+=M[r,c+1:].sum(); M[r,c+1:]=0
        M[-1]=0
    # boundary column n-1 moved to column 0
    rows=np.arange(n-5,n-1); off=(n-1)-rows+4; bd,br=s*dif[rows,off],s*dri[rows,off]
    dif[rows,off]=0; dri[rows,off]=0
    def app(M,b,u):
        p=np.concatenate([np.zeros(4,u.dtype),u,np.zeros(4,u.dtype)]); r=np.einsum('ij,ij->i',M,np.lib.stride_tricks.sliding_window_view(p,9)); r[rows]+=b*u[0]; return r
    kl=ku=9; N=2*n; ab=np.zeros((2*kl+ku+1,N),dt,order='F'); gbsv,=get_lapack_funcs(('gbsv',),(ab,))
    # index map: entry (row 2i+a, col 2(i+j-4)+b)
    ii,jj=np.meshgrid(np.arange(n),np.arange(9),indexing='ij'); ok=(ii+jj-4>=0)&(ii+jj-4<n); idx={}
    for a in(0,1):
        for b in(0,1):
            r,c=2*ii+a,2*(ii+jj-4)+b; idx[a,b]=((kl+ku+r-c)[ok]+(2*kl+ku+1)*c[ok])
    difo,drio=dif[ok],dri[ok]; flat=ab.ravel(order='K')
    u=(1-(1-s)*(2/np.pi)*np.arctan(np.exp(y))).astype(dt); t=np.log(start); out=[]
    for target in np.log(2*np.pi*x):
        for l,r in _time_intervals(t,target,time_step):
            h=r-l; e=[np.exp(l+c*h) for c in NODES]; ab[:]=0; f=ab.reshape(-1,order='F'); rhs=np.zeros((N,3),dt,order='F'); L=[]
            for a in(0,1):
                v=difo+e[a]*drio; bb=bd+e[a]*br; L.append(bb)
                for b in(0,1): f[idx[a,b]]=-h*A[a][b]*v
                rhs[a::2,0]=app(dif,bd,u)+e[a]*app(dri,br,u)
                for b in(0,1): rhs[2*rows+a,1+b]=-h*A[a][b]*bb
            ab[kl+ku]+=1
            _,_,z,info=gbsv(kl,ku,ab,rhs,overwrite_ab=1,overwrite_b=1); assert info==0
            k=z[:,0]-z[:,1:]@np.linalg.solve(np.eye(2)+z[:2,1:],z[:2,0])
            u=u+h/2*(k[::2]+k[1::2]); u[-1]=s*u[0]
        t=target; out.append(u[0])
    return np.array(out)
