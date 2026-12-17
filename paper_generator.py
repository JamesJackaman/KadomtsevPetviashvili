'''
Generate each result of the paper, saving the tables and figures to plots/.
Each step can also be run on its own, see README.md
'''
import os
import setup

#Draw the figures as in the paper with mpl_helper.py, which needs LaTeX
paper_figures = False

#Test 1, convergence in t, x and y against the exact solutions
os.system('python benchmark_generator.py')

#Test 2, the transverse instability of the line soliton and the stability of
#the linearisation
os.system('python transverse_generator.py')
os.system('python linear_stability.py')
os.system('python stability_generator.py')

#Long time runs of Test 1, growth from round-off of Test 2 and dynamics of
#Test 3
os.system('python dynamics_generator.py')

#Tables and figures
os.system('python paper_tables.py')
os.system('python paper_plots.py')
if paper_figures:
    os.system('python paper_figures/paper_figures.py')
