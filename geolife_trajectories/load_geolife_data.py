import pandas as pd
import os
from geolife_trajectories.data_format import DATA_FOLDER_LOCAL, DATA_FOLDER, FILE_EXTENSION, SKIPROWS, NAMES


def get_geolife_frame(start_idx=0, end_idx=-1):
    """
    Imports Geolife data for (all) users to a panda dataframe
    :param start_idx: first user index in the resulting dataframe
    :param end_idx: last user index in the resulting dataframe
    :return: panda data frame containing the geolife data
    """
    frames = []
    for usr_idx, usr in enumerate(sorted(os.listdir(DATA_FOLDER))[start_idx:end_idx], start=start_idx):
        cur_folder = DATA_FOLDER + usr + DATA_FOLDER_LOCAL
        for file_idx, file in enumerate(sorted(os.listdir(cur_folder))):
            if file.endswith(FILE_EXTENSION):
                cur_path = os.path.join(cur_folder, file)
                cur_df = pd.read_csv(cur_path, skiprows=SKIPROWS, header=None, names=NAMES)
                time_stamp = file[:-len(FILE_EXTENSION)]
                frames.append(cur_df.assign(usr_idx=usr_idx, file_idx=file_idx, usr_folder=usr, file=time_stamp))

    df = pd.concat(frames)
    return df