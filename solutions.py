'''
Initial conditions and exact solutions of the KP equation

    (u_t + 6 u u_x + u_xxx)_x + 3 sigma2 u_yy = 0

on the periodic box [0,lx) x [0,ly), where sigma2 = 1 is KP-II and
sigma2 = -1 is KP-I. These are numpy functions f(x,y,t)
'''
import numpy as np
from scipy.special import ellipk, ellipe, ellipj

import riemann_theta

def sech(x):
    return 1/np.cosh(x)

#Line soliton (c/2) sech^2(sqrt(c)/2 (x - pos)), the default initial condition of kp.py
def soliton(x,y,t=0,c=1,pos=10):
    return 0.5 * c * sech(0.5*c**0.5 * (x - pos))**2

#Parameters of the oblique cnoidal wave, where kx = 2 nx K(m)/lx and
#ky = 2 ny K(m)/ly make it periodic on the box
def cnoidal_parameters(a=0,m=0.9,nx=1,ny=1,lx=10,ly=10,sigma2=1):
    K = ellipk(m)
    kx = 2*nx*K/lx
    ky = 2*ny*K/ly
    omega = kx*(6*a + 4*kx**2*(2*m-1)) + 3*sigma2*ky**2/kx
    amplitude = 2*m*kx**2
    mean = a + amplitude*(ellipe(m)/K - (1-m))/m
    return kx, ky, omega, amplitude, mean

#Oblique cnoidal wave u = a + 2 m kx^2 cn^2(kx x + ky y - omega t; m)
def oblique_cnoidal(x,y,t=0,a=0,m=0.9,nx=1,ny=1,lx=10,ly=10,sigma2=1):
    kx, ky, omega, amplitude, mean = cnoidal_parameters(a,m,nx,ny,lx,ly,sigma2)
    cn = ellipj(kx*x + ky*y - omega*t, m)[1]
    return a + amplitude*cn**2

#Antiderivative w = d_x^{-1} u_y of the cnoidal wave, with zero mean
def oblique_cnoidal_w(x,y,t=0,a=0,m=0.9,nx=1,ny=1,lx=10,ly=10,sigma2=1):
    kx, ky, omega, amplitude, mean = cnoidal_parameters(a,m,nx,ny,lx,ly,sigma2)
    return ky/kx*(oblique_cnoidal(x,y,t,a,m,nx,ny,lx,ly,sigma2) - mean)

#Genus two solution u = 2 (log Theta)_xx with kappa = kint/lx, lambda = lint/ly
#and the diagonal hdiag of the Riemann matrix. Returns u(x,y,t), with
#w = d_x^{-1} u_y as its attribute w
def genus2_theta(kint=(1,1),lint=(1,-1),hdiag=(0.85,1.0),lx=10,ly=10,sigma2=1,Nsum=8,Neq=4):
    kappa = np.array(kint)/lx
    lam = np.array(lint)/ly
    H, omega, c = riemann_theta.solve_theta(kappa,lam,hdiag,disp=3*sigma2,Nsum=Nsum,Neq=Neq)
    return riemann_theta.ThetaSolution(H,kappa,lam,omega,Nsum=Nsum)

#Line soliton with a bent crest, 2 k^2 sech^2(k (x - x0) + eps cos(ell y)),
#with the phase folded into one period in x
def bent_soliton(x,y,t=0,k=0.5,eps=0.3,ell=2*np.pi/40,x0=20,lx=40):
    th = k*(x - x0) + eps*np.cos(ell*y)
    th = (th + 0.5*k*lx) % (k*lx) - 0.5*k*lx
    return 2*k**2*sech(th)**2

#Line soliton 2 k^2 sech^2(k xi), xi = x - x0, plus eps times its growing
#transverse mode under KP-I, f(xi) cos(ell y) with f = (e^{b xi} sech(k xi))''
#and b = sqrt(k^2 - ell), scaled to have maximum one. Both are summed over
#their neighbouring images in x
def transverse_mode(x,y,t=0,k=0.5,ell=0.2,eps=1e-5,x0=15,lx=80):
    b = np.sqrt(k**2 - ell)

    def f(xi):
        return np.exp(b*xi)*sech(k*xi)*(b**2 - 2*b*k*np.tanh(k*xi) + k**2*(1 - 2*sech(k*xi)**2))

    fmax = np.max(np.abs(f(np.linspace(-0.5*lx,0.5*lx,40001))))
    u = 0
    for n in (-1,0,1):
        xi = x - x0 + n*lx
        u += 2*k**2*sech(k*xi)**2 + eps*f(xi)/fmax*np.cos(ell*y)
    return u

#Growth rate of the transverse mode under KP-I
def gamma(ell,k=0.5):
    return 4*ell*np.sqrt(k**2 - ell)

#Trigonometric data a cos(2 pi x/lx) (1 + b cos(2 pi (y - y0)/ly))
def cosine(x,y,t=0,a=0.25,b=0.01,lx=40,ly=20,y0=0):
    return a*np.cos(2*np.pi*x/lx)*(1 + b*np.cos(2*np.pi*(y - y0)/ly))

#Resonant waves a cos(x) cos(y) = a/2 (cos(x + y) + cos(x - y))
def resonant_waves(x,y,t=0,a=0.3):
    return a*np.cos(x)*np.cos(y)
