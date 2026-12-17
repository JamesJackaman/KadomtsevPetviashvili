'''
Run stability_solver.py in parallel on both sides of the edge of the unstable
region in stability.pdf, saving the results to data/
'''
import numpy as np
import subprocess
import time
import setup

MaxProcesses = 2 #Maximal number of parallel processes
Processes = []

#Choose degrees, lx, ly, dt and (Mx,My,T) for each panel with p > 1
panels = [(3,2,3,10.,10.,1/32,[(9,25,5.)]),
          (3,3,3,10.,10.,1/32,[(5,6,20.),(9,15,3.),(17,22,5.),(33,64,3.)]),
          (3,2,1,40.,40.,0.05,[(21,13,60.),(41,36,4.6),(81,83,60.)]),
          (5,3,1,80.,2*np.pi/0.24,0.1,[(15,3,50.),(25,7,24.)]),
          (5,3,1,40.,40.,0.1,[(25,28,100.),(25,47,100.)]),
          (5,3,1,2*np.pi,2*np.pi,0.01,[(5,27,3.)])]

#Set up function which counts number of processes running
def checkrunning():
    for p in reversed(range(len(Processes))):
        if Processes[p].poll() is not None:
            del Processes[p]
    return len(Processes)

for (xdegree,ydegree,tdegree,lx,ly,dt,edges) in panels:
    for (Mx,below,T) in edges:
        for My in [below,below+1]: #Linearisation stable, then unstable
            print('(p,r) = (%s,%s), Mx = %s, My = %s' % (xdegree,ydegree,Mx,My))
            process = subprocess.Popen('python stability_solver.py --xdegree %s --ydegree %s --tdegree %s '
                                       '--Mx %s --My %s --lx %s --ly %s --dt %s --T %s '
                                       '> tmp/stability_%s_%s_%s_%s_%s_%s.log 2>&1'
                                       % (xdegree,ydegree,tdegree,Mx,My,lx,ly,dt,T,
                                          xdegree,ydegree,Mx,My,lx,ly), shell=True)
            Processes.append(process)

            while checkrunning()==MaxProcesses:
                time.sleep(1)

while checkrunning()!=0:
    time.sleep(1)

print('Data generation complete')
