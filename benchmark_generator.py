'''
Generate the convergence benchmarks of Test 1 in parallel. Each benchmark
refines one direction in benchmark.py and is saved to data/
'''
import subprocess
import time
import setup

MaxProcesses = 2 #Maximal number of parallel processes
Processes = []

#Choose direction, initial condition (see exact_chooser in error_dump.py),
#sigma2 and degree for each benchmark
benchmarks = [('t',2,-1,1),('t',2,-1,2),('t',2,-1,3),
              ('x',2,-1,1),('x',2,-1,3),('x',2,-1,5),
              ('y',2,-1,1),('y',2,-1,2),('y',2,-1,3),('y',2,-1,4),('y',2,-1,5),
              ('xy',2,1,1),('xy',2,1,3),('xy',1,-1,3),('xy',1,1,3)]

#Set up function which counts number of processes running
def checkrunning():
    for p in reversed(range(len(Processes))):
        if Processes[p].poll() is not None:
            del Processes[p]
    return len(Processes)


File = open('data/benchmark.log','w')
File.write('Initialising benchmarking \n')
File.close()

counter = 0
for (direction,ic,sigma2,degree) in benchmarks:
    counter += 1

    File = open('data/benchmark.log','a')
    File.write('Benchmarking in %s for initial condition %s with sigma2 = %s and degree %s... \n'
               % (direction,ic,sigma2,degree))
    File.close()
    process = subprocess.Popen('python benchmark.py --direction %s --ic %s --sigma2 %s --degree %s'
                               % (direction,ic,sigma2,degree),shell=True)
    Processes.append(process)

    print('-----%d percent of runs initialised-----' % (100.*counter/len(benchmarks)))

    while checkrunning()==MaxProcesses:
        time.sleep(1)

while checkrunning()!=0:
    time.sleep(1)

File = open('data/benchmark.log','a')
File.write('Benchmarking complete! \n')
File.close()
print('Benchmarking complete!')
