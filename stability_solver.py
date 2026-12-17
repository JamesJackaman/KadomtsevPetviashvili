'''
Run the scheme under KP-II from u0 = 1e-3 cos(2 pi x/lx), independent of y,
and save the norm of W after each step to data/, stopping once it reaches 1e-6
'''
#Global imports
from firedrake import *
import numpy as np
import argparse
import pickle

#Local imports
import kp
import setup

def stability_solver(xdegree,ydegree,tdegree,Mx,My,lx,ly,dt,T):
    data = {'xdegree': xdegree, 'ydegree': ydegree, 'tdegree': tdegree, 'Mx': Mx, 'My': My,
            'lx': lx, 'ly': ly, 'dt': dt, 'T': T, 'time': [], 'normw': []}

    def initial(x,y,t=0):
        return 1e-3*np.cos(2*np.pi*x/lx)

    def monitor(t,u,v,w):
        data['time'].append(t)
        data['normw'].append(norm(w))
        return data['normw'][-1]>1e-6

    p = kp.default_parameters()
    p.N = int(round(T/dt))
    p.dt = Constant(dt)
    p.Mx = Mx
    p.My = My
    p.lx = lx
    p.ly = ly
    p.degree_x = xdegree
    p.degree_y = ydegree
    p.time_deg = tdegree
    p.tol = 1e-12
    p.sigma2 = 1
    p.initial_condition = initial
    p.verbose = False
    p.monitor = monitor
    p.plots = False

    out = kp.kp(p)

    #Save the invariants with the rest
    data.update(out)
    file = open('data/stability_%s_%s_%s_%s_%s_%s.pickle' % (xdegree,ydegree,Mx,My,lx,ly),'wb')
    pickle.dump(data,file)
    file.close()

    return -1

if __name__=="__main__":
    #Stop PETSc listing the flags as unused options
    PETSc.Options()['options_left'] = 'no'
    parser = argparse.ArgumentParser(description='Specify parameters for stability_solver',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--xdegree',action="store",type=int,default=3,help='Degree in x')
    parser.add_argument('--ydegree',action="store",type=int,default=2,help='Degree in y')
    parser.add_argument('--tdegree',action="store",type=int,default=1,help='Degree in time')
    parser.add_argument('--Mx',action="store",type=int,default=41,help='Number of elements in x')
    parser.add_argument('--My',action="store",type=int,default=37,help='Number of elements in y')
    parser.add_argument('--lx',action="store",type=float,default=40.,help='Length in x')
    parser.add_argument('--ly',action="store",type=float,default=40.,help='Length in y')
    parser.add_argument('--dt',action="store",type=float,default=0.05,help='Time step')
    parser.add_argument('--T',action="store",type=float,default=4.6,help='Final time')
    para = vars(parser.parse_args())
    stability_solver(para['xdegree'],para['ydegree'],para['tdegree'],para['Mx'],para['My'],
                     para['lx'],para['ly'],para['dt'],para['T'])
