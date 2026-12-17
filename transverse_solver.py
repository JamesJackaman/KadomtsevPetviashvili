'''
Run the line soliton of Test 2 on [0,80) x [0,2 pi/ell), perturbed by its
growing mode under KP-I, and save the norm of U_y and the invariants to data/
'''
#Global imports
from firedrake import *
import numpy as np
import argparse
import pickle
from functools import partial

#Local imports
import kp
from solutions import *
import setup

def transverse_solver(ell,sigma2):
    data = {'ell': ell, 'sigma2': sigma2, 'time': [], 'normuy': []}

    #Coordinate 0 is y
    def monitor(t,u,v,w):
        data['time'].append(t)
        data['normuy'].append(norm(u.dx(0)))

    p = kp.default_parameters()
    p.N = 400
    p.dt = Constant(0.05)
    p.Mx = 51
    p.My = 6
    p.lx = 80.
    p.ly = 2*np.pi/ell
    p.degree_x = 5
    p.degree_y = 3
    p.time_deg = 1
    p.tol = 1e-12
    p.sigma2 = sigma2
    p.initial_condition = partial(transverse_mode,k=0.5,ell=ell,eps=1e-5,x0=15,lx=80.)
    p.verbose = False
    p.monitor = monitor
    p.plots = False

    out = kp.kp(p)

    #Save the invariants with the rest
    data.update(out)
    file = open('data/transverse_%s_%s.pickle' % (ell,sigma2),'wb')
    pickle.dump(data,file)
    file.close()

    return -1

if __name__=="__main__":
    #Stop PETSc listing the flags as unused options
    PETSc.Options()['options_left'] = 'no'
    parser = argparse.ArgumentParser(description='Specify parameters for transverse_solver',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--ell',action="store",type=float,default=0.2,help='Wave number in y of the growing mode')
    parser.add_argument('--sigma2',action="store",type=int,default=-1,help='1 for KP-II and -1 for KP-I')
    para = vars(parser.parse_args())
    transverse_solver(para['ell'],para['sigma2'])
