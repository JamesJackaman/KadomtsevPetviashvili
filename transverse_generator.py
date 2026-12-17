'''
Run the transverse instability runs of Test 2 in parallel through
transverse_solver.py, saving the results to data/
'''
import numpy as np
import subprocess
import time
import setup

MaxProcesses = 2 #Maximal number of parallel processes
Processes = []

#Choose ell and sigma2 for each run
runs = []
for ell in [2*np.pi/40,0.2,0.24]:
    for sigma2 in [-1,1]:
        runs.append((ell,sigma2))

#Set up function which counts number of processes running
def checkrunning():
    for p in reversed(range(len(Processes))):
        if Processes[p].poll() is not None:
            del Processes[p]
    return len(Processes)

for (ell,sigma2) in runs:
    print('ell =', ell, 'sigma2 =', sigma2)
    process = subprocess.Popen('python transverse_solver.py --ell %s --sigma2 %s > tmp/transverse_%s_%s.log 2>&1'
                               % (ell,sigma2,ell,sigma2), shell=True)
    Processes.append(process)

    while checkrunning()==MaxProcesses:
        time.sleep(1)

while checkrunning()!=0:
    time.sleep(1)

print('Data generation complete')
