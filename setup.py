'''
Creates the subdirectories required to save data and plots
'''
import os

#Create directories
if os.path.isdir("plots")==False:
    os.system("mkdir plots")
if os.path.isdir("tmp")==False:
    os.system("mkdir tmp")
if os.path.isdir("data")==False:
    os.system("mkdir data")
