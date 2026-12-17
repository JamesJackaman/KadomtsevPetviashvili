'''
Linear stability of the scheme under KP-II, using numpy and scipy only. For
each Fourier mode theta = 2 pi k/Mx in x and each eigenvalue i mu of D_y the
linearisation about zero acts as the p x p matrix

    L = D_x A + 3 mu^2 K,

where D_x, A and K are the derivative, stiffness and antiderivative in x. The
linearisation is unstable if L has an eigenvalue with non-zero real part. When
run, prints whether the linearisation is stable on the meshes of the tests, and
saves the maps of stability.pdf to data/
'''
import numpy as np
import pickle
import scipy.linalg as sla
from numpy.polynomial.legendre import leggauss, legroots, legder

import setup

#Choose title, tests (p,r,lx,ly) and meshes (Mx,My) of each panel
panels = [('Test 1, $(3,2)$',[(3,2,10,10)],[(9,9)]),
          ('Test 1, $(3,3)$',[(3,3,10,10)],[(5,5),(9,9),(17,17),(25,25),(33,33)]),
          ('Test 2, $(3,2)$',[(3,2,40,40)],[(41,32),(41,48)]),
          ('Test 2, $(5,3)$',[(5,3,80,40),(5,3,80,2*np.pi/0.2),(5,3,80,2*np.pi/0.24)],[(51,6)]),
          ('Test 3, $(5,3)$, $[0,40)^2$',[(5,3,40,40)],[(25,21)]),
          (r'Test 3, $(5,3)$, $[0,2\pi)^2$',[(5,3,2*np.pi,2*np.pi)],[(7,13)])]

#Gauss-Lobatto nodes on [0,1]
def nodes(p):
    if p==1:
        return np.array([0.,1.])
    c = np.zeros(p+1)
    c[p] = 1
    return 0.5*(np.concatenate(([-1.],legroots(legder(c)),[1.]))+1)

#Lagrange basis with nodes nd and its derivative at the points x
def lagrange(nd,x):
    n = len(nd)
    Vi = np.linalg.inv(np.vander(nd,n,increasing=True))
    V = np.vander(x,n,increasing=True)
    dV = np.zeros_like(V)
    for k in range(1,n):
        dV[:,k] = k*x**(k-1)
    return V@Vi, dV@Vi

#Mass, derivative and stiffness matrices of the unit element
def element(p):
    x, w = leggauss(2*p+2)
    x = 0.5*(x+1)
    w = 0.5*w
    B, dB = lagrange(nodes(p),x)
    return B.T@(w[:,None]*B), B.T@(w[:,None]*dB), dB.T@(w[:,None]*dB)

#Matrices of the Fourier mode theta on a mesh of unit elements
def block(p,theta):
    Me, Ce, Se = element(p)
    B = np.zeros((p+1,p),dtype=complex)
    B[:p,:p] = np.eye(p)
    B[p,0] = np.exp(1j*theta)
    return B.conj().T@Me@B, B.conj().T@Ce@B, B.conj().T@Se@B

#D_x, A and K of the Fourier mode theta
def operators(p,theta):
    M, C, S = block(p,theta)
    Mi = np.linalg.inv(M)
    D = Mi@C
    A = Mi@S
    #Invert D_x on functions with zero mean
    if theta==0:
        one = np.ones(p)
        Pi = np.eye(p) - np.outer(one,one@M)/(one@M@one)
        return D, A, Pi@np.linalg.pinv(D@Pi)@Pi
    return D, A, np.linalg.inv(D)

#Eigenvalues i mu of D_y with mu > 0, on My elements of size hy
def spectrum_y(r,My,hy):
    mu = []
    for j in range(My):
        M, C, S = block(r,2*np.pi*j/My)
        mu.append(np.abs(sla.eigvals(C,M).imag))
    mu = np.unique(np.round(np.concatenate(mu),11))
    return mu[mu>1e-9]/hy

#Check if the linearisation is unstable on each mesh (My,Mx), with Mx odd
def unstable(p,r,lx,ly,Mxs,Mys):
    #Collect mu of each mesh in y
    mu = []
    index = []
    for i in range(len(Mys)):
        mu.append(spectrum_y(r,Mys[i],ly/Mys[i]))
        index.append(np.full(len(mu[-1]),i))
    mu = np.concatenate(mu)
    index = np.concatenate(index)

    #Largest real part and largest modulus of an eigenvalue on each mesh
    growth = np.zeros((len(Mys),len(Mxs)))
    size = np.zeros((len(Mys),len(Mxs)))
    for j in range(len(Mxs)):
        hx = lx/Mxs[j]
        s = 3*(mu*hx**2)**2
        #Only theta in [0,pi), as -theta gives the conjugates
        for k in range((Mxs[j]-1)//2+1):
            D, A, K = operators(p,2*np.pi*k/Mxs[j])
            eigenvalues = np.linalg.eigvals((D@A)[None] + s[:,None,None]*K[None])/hx**3
            np.maximum.at(growth[:,j],index,np.abs(eigenvalues.real).max(axis=1))
            np.maximum.at(size[:,j],index,np.abs(eigenvalues).max(axis=1))
    #Take real parts below 1e-10 of the largest eigenvalue as round-off
    return growth>1e-10*size


if __name__=="__main__":
    #Check the meshes of the tests, also those with p = 1, which are not in stability.pdf
    p1 = ('Tests 1 and 2, $p = 1$',[(1,1,10,10),(1,2,40,40)],[(9,9),(17,17),(33,33),(65,65),(123,48)])
    for (title,tests,meshes) in panels + [p1]:
        for (Mx,My) in meshes:
            verdict = 'stable'
            for (p,r,lx,ly) in tests:
                if unstable(p,r,lx,ly,[Mx],[My])[0,0]:
                    verdict = 'unstable'
            print('%s, Mx = %s, My = %s: %s' % (title.replace('$',''),Mx,My,verdict))

    #Save the map of each panel, combining its boxes
    Mxs = np.arange(3,152,2)
    Mys = np.arange(2,151)
    maps = []
    for (title,tests,meshes) in panels:
        bad = np.zeros((len(Mys),len(Mxs)),dtype=bool)
        for (p,r,lx,ly) in tests:
            bad = bad | unstable(p,r,lx,ly,Mxs,Mys)
        maps.append(bad)
        print('%s: unstable on %s of %s meshes' % (title.replace('$',''),bad.sum(),bad.size))

    file = open('data/maps.pickle','wb')
    pickle.dump({'Mx': Mxs, 'My': Mys, 'maps': maps},file)
    file.close()
