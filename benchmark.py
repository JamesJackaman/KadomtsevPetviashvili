'''
Refine one direction with error_dump.py, and save the errors and the
experimental order of convergence to data/. Run as

    python benchmark.py --direction x --ic 2 --sigma2 -1 --degree 3

to refine x for initial condition 2 (see error_dump.py) with sigma2 = -1 and
degree 3. The direction is t, x, y or xy (x and y together)
'''
import numpy as np
import subprocess
import pickle
import argparse
import os
import setup

T = 1.
tol = 1e-12

#Choose refinement levels and fixed parameters
def level_chooser(direction,ic,degree):
    #Resolve the directions which are not refined
    c = {'N': 32, 'Mx': 9, 'My': 9, 'xdegree': 9, 'ydegree': 9, 'tdegree': 3}
    meshes = {1: [9,17,33,65], 2: [9,17,33,65], 3: [5,9,17,33], 4: [5,9,17,33], 5: [5,9,13,17,21]}
    if direction=='t':
        c['tdegree'] = degree
        levels = {1: [16,32,64,128], 2: [4,8,16,32,64], 3: [1,2,4,8,16]}[degree]
    elif direction=='x':
        c['xdegree'] = degree
        levels = meshes[degree]
    elif direction=='y':
        c['ydegree'] = degree
        levels = meshes[degree]
    elif direction=='xy':
        c['xdegree'] = degree
        c['ydegree'] = degree
        levels = meshes[degree]
        #One more mesh and smaller time steps for the cnoidal wave
        if ic==1:
            c['N'] = 50
            levels = [5,9,17,25,33]
    else:
        raise ValueError("Invalid choice of direction")
    return levels, c

def benchmark(direction,ic,sigma2,degree):
    refinements, c = level_chooser(direction,ic,degree)
    levels = []
    #Loop over levels, with n time steps or elements
    for n in refinements:
        if direction=='t':
            c['N'] = n
        if direction in ['x','xy']:
            c['Mx'] = n
        if direction in ['y','xy']:
            c['My'] = n

        name = 'tmp/benchmark_tmp%s_%s_%s_%s_%s_%s_%s_%s' % (ic,sigma2,c['N'],c['Mx'],c['My'],c['xdegree'],
                                                             c['ydegree'],c['tdegree'])
        dump_name = name + '.pickle'

        #Remove the errors of an earlier run
        if os.path.isfile(dump_name):
            os.remove(dump_name)

        process = subprocess.Popen('python error_dump.py --ic %s --sigma2 %s --N %s --Mx %s --My %s --xdegree %s '
                                   '--ydegree %s --tdegree %s --T %s --tol %s > %s.log 2>&1'
                                   % (ic,sigma2,c['N'],c['Mx'],c['My'],c['xdegree'],c['ydegree'],c['tdegree'],
                                      T,tol,name), shell=True)
        process.wait()
        if process.returncode!=0:
            File = open('data/benchmark.log','a')
            File.write('ERROR: level %s failed in %s for initial condition %s with sigma2 = %s and degree %s \n'
                       % (n,direction,ic,sigma2,degree))
            File.close()

        try:
            with open(dump_name,'rb') as file:
                level = pickle.load(file)
        except Exception as e:
            print('Loading %s failed with' % dump_name)
            print('Error : ' + str(e))
            level = {'enorm': 0.9, 'enormh1': 0.9, 'enorml2': 0.9, 'enormw': 0.9, 'enormwl2': 0.9,
                     'mass': [0.9,0.9], 'momentum': [0.9,0.9], 'energy': [0.9,0.9]}

        #Compute EOC, with step size proportional to 1/n
        level['n'] = n
        if len(levels)>0:
            old = levels[-1]
            for key in ['','h1','l2','w','wl2']:
                level['eoc'+key] = np.log(old['enorm'+key]/level['enorm'+key]) / np.log(n/old['n'])
            print('n =', n, 'EOC =', level['eoc'], 'EOC H1 =', level['eoch1'], 'EOC w =', level['eocw'])

        levels.append(level)

    #Save data
    data = {'direction': direction, 'ic': ic, 'sigma2': sigma2, 'degree': degree, 'levels': levels}
    file = open('data/benchmark_%s_%s_%s_%s.pickle' % (direction,ic,sigma2,degree),'wb')
    pickle.dump(data,file)
    file.close()

    File = open('data/benchmark.log','a')
    File.write('...benchmarking in %s for initial condition %s with sigma2 = %s and degree %s complete. \n'
               % (direction,ic,sigma2,degree))
    File.close()

    return -1

if __name__=="__main__":
    parser = argparse.ArgumentParser(description='Specify parameters chosen for benchmarking',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--direction',action="store",type=str,default='x',help='Direction to refine, t, x, y or xy')
    parser.add_argument('--ic',action="store",type=int,default=2,
                        help='1 for the cnoidal wave and 2 for the genus two solution')
    parser.add_argument('--sigma2',action="store",type=int,default=-1,help='1 for KP-II and -1 for KP-I')
    parser.add_argument('--degree',action="store",type=int,default=3,help='Degree in the direction to refine')

    para = vars(parser.parse_args())

    benchmark(para['direction'],para['ic'],para['sigma2'],para['degree'])
