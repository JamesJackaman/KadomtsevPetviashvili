'''
Run each case of dynamics_solver.py in parallel, saving the results to data/
'''
import subprocess
import time
import setup

MaxProcesses = 2 #Maximal number of parallel processes
Processes = []

#Choose cases
cases = ['cnoidal_q1','cnoidal_q2','cnoidal_q3',
         'roundoff','roundoff_stable','roundoff_p1',
         'bent_kp1','bent_kp2','trig','resonant_kp1','resonant_kp2']

#Set up function which counts number of processes running
def checkrunning():
    for p in reversed(range(len(Processes))):
        if Processes[p].poll() is not None:
            del Processes[p]
    return len(Processes)

for case in cases:
    print('case =', case)
    process = subprocess.Popen('python dynamics_solver.py --case %s > tmp/dynamics_%s.log 2>&1' % (case,case),
                               shell=True)
    Processes.append(process)

    while checkrunning()==MaxProcesses:
        time.sleep(1)

while checkrunning()!=0:
    time.sleep(1)

print('Data generation complete')
