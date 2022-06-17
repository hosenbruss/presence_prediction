import os

#Specification for geolife data
DATA_FOLDER_LOCAL= '/Trajectory'
DATA_FOLDER= os.getcwd() + '/geolife_trajectories/Data/'
FILE_EXTENSION='.plt'
SKIPROWS=6
NAMES=['lat','long','idx','alt','date','datestr','timestr']
N_USERS=181