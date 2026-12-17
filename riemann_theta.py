'''
Riemann theta function solutions u = 2 (log Theta)_xx of the KP equation,

    Theta(z) = sum_n exp(-pi n^T H n) cos(2 pi n.z),
    z = kappa x + lambda y + omega t,

where kappa and lambda are fixed. Inserting Theta into the Hirota bilinear form
of KP, (D_x^4 + D_x D_t + disp D_y^2 + c) Theta.Theta = 0, gives one equation
for each lattice vector n, which is linear in omega and c. The diagonal of H
is given, and the off diagonal entries are found by least squares
'''
import numpy as np
import itertools
from scipy.optimize import least_squares

#All integer vectors n in Z^g with |n_i| <= N
def lattice(g,N):
    return np.array(list(itertools.product(range(-N,N+1),repeat=g)))

#One of each pair n and -n, which give the same equation
def equations(g,Neq):
    return np.array([n for n in lattice(g,Neq) if tuple(n)>=tuple(-n)])

#Equations as a linear system A theta = -b for theta = (omega, c), summed
#over the lattice vectors js
def hirota_system(H,kap,lam,disp,ns,js):
    g = len(kap)
    A = np.zeros((len(ns),g+1))
    b = np.zeros(len(ns))
    for i in range(len(ns)):
        n = ns[i]
        s = 2*js - n
        a = np.exp(-np.pi*(np.sum((js @ H)*js,axis=1)
                           + np.sum(((n-js) @ H)*(n-js),axis=1)))
        ks = s @ kap
        ls = s @ lam
        A[i,:g] = -4*np.pi**2 * (a*ks) @ s
        A[i,g] = np.sum(a)
        b[i] = np.sum(a*(16*np.pi**4*ks**4 - 4*np.pi**2*disp*ls**2))

    #Scale each equation by its largest coefficient
    scale = np.maximum(np.abs(A).max(axis=1),np.abs(b))
    scale[scale==0] = 1
    return A/scale[:,None], b/scale

#Least squares omega and c for a given H, and the residual
def solve_linear(H,kap,lam,disp=3.0,Nsum=8,Neq=4):
    g = len(kap)
    A, b = hirota_system(H,kap,lam,disp,equations(g,Neq),lattice(g,Nsum))
    theta = np.linalg.lstsq(A,-b,rcond=None)[0]
    return theta[:g], theta[g], np.abs(A @ theta + b).max()

#Solve for the off diagonal entries of H, bounded by sqrt(H_ii H_jj), and
#omega and c
def solve_theta(kap,lam,hdiag,disp=3.0,Nsum=8,Neq=4,tol=1e-12):
    g = len(kap)
    ns = equations(g,Neq)
    js = lattice(g,Nsum)
    off = np.tril_indices(g,-1)

    def unpack(p):
        H = np.diag(np.asarray(hdiag,dtype=float))
        H[off] = p
        return H + H.T - np.diag(np.diag(H))

    def residual(p):
        A, b = hirota_system(unpack(p),kap,lam,disp,ns,js)
        theta = np.linalg.lstsq(A,-b,rcond=None)[0]
        return A @ theta + b

    bound = np.sqrt(np.asarray(hdiag)[off[0]]*np.asarray(hdiag)[off[1]])
    r = least_squares(residual,np.zeros(len(bound)),bounds=(-bound,bound),
                      xtol=1e-15,ftol=1e-15,gtol=1e-15)

    H = unpack(r.x)
    om, c, res = solve_linear(H,kap,lam,disp,Nsum,Neq)
    if res>tol:
        raise ValueError('No theta function solution found, the residual is %.1e' % res)
    return H, om, c


#u = 2 (log Theta)_xx and w = d_x^{-1} u_y = 2 (log Theta)_xy, summing the
#theta series and its derivatives term by term
class ThetaSolution:
    def __init__(self,H,kap,lam,om,Nsum=8):
        self.kap = np.asarray(kap)
        self.lam = np.asarray(lam)
        self.om = np.asarray(om)
        self.ns = lattice(len(kap),Nsum)
        self.q = np.exp(-np.pi*np.sum((self.ns @ H)*self.ns,axis=1))

    #Theta and its derivatives in x and y up to second order
    def derivatives(self,x,y,t):
        T, Tx, Ty, Txx, Txy = 0, 0, 0, 0, 0
        for n, q in zip(self.ns,self.q):
            nk = 2*np.pi*(n @ self.kap)
            nl = 2*np.pi*(n @ self.lam)
            ph = nk*x + nl*y + 2*np.pi*(n @ self.om)*t
            C = q*np.cos(ph)
            S = q*np.sin(ph)
            T += C
            Tx -= nk*S
            Ty -= nl*S
            Txx -= nk**2*C
            Txy -= nk*nl*C
        return T, Tx, Ty, Txx, Txy

    def __call__(self,x,y,t=0):
        T, Tx, Ty, Txx, Txy = self.derivatives(x,y,t)
        return 2*(Txx/T - (Tx/T)**2)

    def w(self,x,y,t=0):
        T, Tx, Ty, Txx, Txy = self.derivatives(x,y,t)
        return 2*(Txy/T - Tx*Ty/T**2)


if __name__=="__main__":
    #Genus two solution of Test 1 under KP-I and KP-II
    kap = np.array([1,1])/10
    lam = np.array([1,-1])/10
    for name, sigma2 in [('KP-I',-1),('KP-II',1)]:
        H, om, c = solve_theta(kap,lam,(0.85,1.0),disp=3*sigma2)
        print('%s:' % name)
        print('H =', H)
        print('omega =', om)
        print('c =', c)
        print('residual =', solve_linear(H,kap,lam,disp=3*sigma2)[2])
