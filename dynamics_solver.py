'''
Run kp.py for one of the cases below, and save the norm of W, the invariants
and snapshots of U to data/. With --plots, U and W are also saved to plots/
for ParaView
'''
#Global imports
from firedrake import *
import numpy as np
import argparse
import pickle
from functools import partial

#Local imports
import kp
import coordinates
from solutions import *
import setup

#Choose parameters for each case
def case_chooser(case):
    #Test 1, the cnoidal wave under KP-II over long time with q = 1, 2 and 3
    if case in ['cnoidal_q1','cnoidal_q2','cnoidal_q3']:
        c = {'lx': 10., 'ly': 10., 'Mx': 9, 'My': 9, 'xdegree': 3, 'ydegree': 2, 'tdegree': 1, 'dt': 0.1,
             'T': 100., 'tol': 1e-12, 'sigma2': 1, 'initial': oblique_cnoidal, 'snaps': []}
        if case=='cnoidal_q2':
            c['tdegree'] = 2
        elif case=='cnoidal_q3':
            c['tdegree'] = 3
    #Test 2, growth from round-off of the line soliton under KP-II
    elif case in ['roundoff','roundoff_stable','roundoff_p1']:
        c = {'lx': 40., 'ly': 40., 'Mx': 41, 'My': 48, 'xdegree': 3, 'ydegree': 2, 'tdegree': 1, 'dt': 0.05,
             'T': 4., 'tol': 1e-12, 'sigma2': 1, 'initial': partial(soliton,pos=20), 'snaps': []}
        if case=='roundoff_stable':
            c['My'] = 32
        elif case=='roundoff_p1':
            c['Mx'] = 123
            c['xdegree'] = 1
    #Test 3, the bent line soliton under KP-I and KP-II
    elif case in ['bent_kp1','bent_kp2']:
        c = {'lx': 40., 'ly': 40., 'Mx': 25, 'My': 21, 'xdegree': 5, 'ydegree': 3, 'tdegree': 1, 'dt': 0.1,
             'T': 40., 'tol': 1e-10, 'sigma2': -1, 'initial': bent_soliton, 'snaps': [0.,10.,25.,40.]}
        if case=='bent_kp2':
            c['sigma2'] = 1
    #Test 3, trigonometric waves under KP-I, translated by half an element in y
    elif case=='trig':
        c = {'lx': 40., 'ly': 20., 'Mx': 25, 'My': 22, 'xdegree': 5, 'ydegree': 3, 'tdegree': 1, 'dt': 0.05,
             'T': 62., 'tol': 1e-10, 'sigma2': -1, 'initial': partial(cosine,y0=0.5*20/22),
             'snaps': [0.,20.,30.,40.,50.,60.]}
    #Test 3, resonant waves under KP-I and KP-II
    elif case in ['resonant_kp1','resonant_kp2']:
        c = {'lx': 2*np.pi, 'ly': 2*np.pi, 'Mx': 7, 'My': 13, 'xdegree': 5, 'ydegree': 3, 'tdegree': 1, 'dt': 0.005,
             'T': 15., 'tol': 1e-10, 'sigma2': -1, 'initial': resonant_waves, 'snaps': [0.,5.,10.,15.]}
        if case=='resonant_kp2':
            c['sigma2'] = 1
    else:
        raise ValueError("Invalid choice of case")
    return c


def dynamics_solver(case,plots):
    c = case_chooser(case)

    #Initialise output dictionary
    data = {'case': case, 'lx': c['lx'], 'ly': c['ly'], 'Mx': c['Mx'], 'My': c['My'], 'xdegree': c['xdegree'],
            'ydegree': c['ydegree'], 'tdegree': c['tdegree'], 'dt': c['dt'], 'T': c['T'], 'tol': c['tol'],
            'sigma2': c['sigma2'], 'time': [], 'normw': [], 'snaps': {}}

    def monitor(t,u,v,w):
        if t==0:
            data['x'], data['y'] = coordinates.dof_coordinates(u.function_space())
        data['time'].append(t)
        data['normw'].append(norm(w))
        for ts in c['snaps']:
            if abs(t-ts)<0.5*c['dt']:
                data['snaps'][ts] = u.dat.data_ro.copy()

    p = kp.default_parameters()
    p.N = int(round(c['T']/c['dt']))
    p.dt = Constant(c['dt'])
    p.Mx = c['Mx']
    p.My = c['My']
    p.lx = c['lx']
    p.ly = c['ly']
    p.degree_x = c['xdegree']
    p.degree_y = c['ydegree']
    p.time_deg = c['tdegree']
    p.tol = c['tol']
    p.sigma2 = c['sigma2']
    p.initial_condition = c['initial']
    p.verbose = False
    p.monitor = monitor
    p.plots = plots
    p.plots_file = 'plots/dynamics_%s.pvd' % case
    p.plots_every = 10 #Includes the times of the figures

    out = kp.kp(p)

    #Save the invariants with the rest
    data.update(out)
    file = open('data/dynamics_%s.pickle' % case,'wb')
    pickle.dump(data,file)
    file.close()

    return -1

if __name__=="__main__":
    #Stop PETSc listing the flags as unused options
    PETSc.Options()['options_left'] = 'no'
    parser = argparse.ArgumentParser(description='Specify parameters for dynamics_solver',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--case',action="store",type=str,default='bent_kp1',help='Case to run, see case_chooser')
    parser.add_argument('--plots',action="store_true",help='Save snapshots of the solution to plots/ for ParaView')
    para = vars(parser.parse_args())
    dynamics_solver(para['case'],para['plots'])
