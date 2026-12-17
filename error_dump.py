'''
Run kp.py from an exact solution and save the errors and the invariants to tmp/
'''
#Global imports
from firedrake import *
import numpy as np
import argparse
import pickle
from functools import partial
from irksome import create_time_quadrature

#Local imports
import kp
import coordinates
from solutions import *
import setup

#Specify exact solution u and w = d_x^{-1} u_y on [0,10)^2
def exact_chooser(ic,sigma2):
    if ic==1:
        #Oblique cnoidal wave
        exactsol = partial(oblique_cnoidal,m=0.9,nx=1,ny=1,lx=10,ly=10,sigma2=sigma2)
        exactw = partial(oblique_cnoidal_w,m=0.9,nx=1,ny=1,lx=10,ly=10,sigma2=sigma2)
    elif ic==2:
        #Genus two solution
        exactsol = genus2_theta(kint=(1,1),lint=(1,-1),hdiag=(0.85,1.0),lx=10,ly=10,sigma2=sigma2)
        exactw = exactsol.w
    else:
        raise ValueError("Invalid choice of initial condition")

    return exactsol, exactw


def error_dump(ic,sigma2,N,Mx,My,xdegree,ydegree,tdegree,T,tol):

    exactsol, exactw = exact_chooser(ic,sigma2)

    #Interpolate the exact solution two degrees higher on the same mesh
    y_element = FiniteElement('CG',interval,degree=ydegree+2)
    x_element = FiniteElement('CG',interval,degree=xdegree+2)

    #Set up the five point Gauss rule on [0,1]
    rule = create_time_quadrature(9)
    points, weights = rule.get_points()[:,0], rule.get_weights()

    #Initialise errors at the nodes and at the Gauss points
    eu = []
    euh1 = []
    ew = []
    eu_in = []
    ew_in = []

    def monitor(t,u,v,w):
        if t==0:
            return
        V = FunctionSpace(u.function_space().mesh(),TensorProductElement(y_element,x_element))
        ue = coordinates.set_from_numpy(Function(V),exactsol,t)
        we = coordinates.set_from_numpy(Function(V),exactw,t)
        #End of a time step, or inside it
        if abs(t*N/T - round(t*N/T)) < 1e-6:
            eu.append(errornorm(ue,u))
            euh1.append(errornorm(ue,u,'H1'))
            ew.append(errornorm(we,w))
        else:
            eu_in.append(errornorm(ue,u))
            ew_in.append(errornorm(we,w))

    p = kp.default_parameters()
    p.N = N
    p.dt = Constant(T/N)
    p.Mx = Mx
    p.My = My
    p.lx = 10
    p.ly = 10
    p.degree_x = xdegree
    p.degree_y = ydegree
    p.time_deg = tdegree
    p.tol = tol
    p.sigma2 = sigma2
    p.initial_condition = exactsol
    p.verbose = False
    p.monitor = monitor
    p.sample_points = list(points)
    p.plots = False

    out = kp.kp(p)

    #L2(0,T) norm by Gauss quadrature
    def l2norm(e):
        return np.sqrt(T/N*np.sum(np.tile(weights,N)*np.array(e)**2))

    #Errors in l^infty(L2), l^infty(H1) and L2(L2)
    dump = {'enorm': max(eu), 'enormh1': max(euh1), 'enorml2': l2norm(eu_in),
            'enormw': max(ew), 'enormwl2': l2norm(ew_in)}

    #Save the invariants at t = 0 and after each step
    dump.update(out)

    filename = 'tmp/benchmark_tmp%s_%s_%s_%s_%s_%s_%s_%s.pickle' % (ic,sigma2,N,Mx,My,xdegree,ydegree,tdegree)
    file = open(filename,'wb')
    pickle.dump(dump,file)
    file.close()

    return -1

if __name__=="__main__":

    #Stop PETSc listing the flags as unused options
    PETSc.Options()['options_left'] = 'no'

    parser = argparse.ArgumentParser(description='Specify parameters chosen for solving scheme',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--ic',action="store",type=int,default=2,
                        help='1 for the cnoidal wave and 2 for the genus two solution')
    parser.add_argument('--sigma2',action="store",type=int,default=-1,help='1 for KP-II and -1 for KP-I')
    parser.add_argument('--N',action="store",type=int,default=32,help='Number of time steps')
    parser.add_argument('--Mx',action="store",type=int,default=9,help='Number of elements in x')
    parser.add_argument('--My',action="store",type=int,default=9,help='Number of elements in y')
    parser.add_argument('--xdegree',action="store",type=int,default=3,help='Degree in x')
    parser.add_argument('--ydegree',action="store",type=int,default=9,help='Degree in y')
    parser.add_argument('--tdegree',action="store",type=int,default=3,help='Degree in time')
    parser.add_argument('--T',action="store",type=float,default=1.,help='Final time')
    parser.add_argument('--tol',action="store",type=float,default=1e-12,help='Newton tolerance')

    para = vars(parser.parse_args())

    error_dump(para['ic'],para['sigma2'],para['N'],para['Mx'],para['My'],para['xdegree'],
               para['ydegree'],para['tdegree'],para['T'],para['tol'])
