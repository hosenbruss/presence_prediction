import numpy as np
import pandas as pd
from packages.utils.paths import DATA_PATH
import torch
import math
from torch.nn.functional import one_hot

#TODO modify for all data
df = pd.read_csv(DATA_PATH + '/user_000.csv')

# Get full trajectory information
x_traj_list = [
    df['lat'].to_numpy(),
    df['long'].to_numpy(),
    df['distance_2_home'].to_numpy()]
for i in range(10):
    x_traj_list.append(df['distance_2_ip_' + str(i)].to_numpy())
x_traj = torch.from_numpy(np.stack(x_traj_list).T)

# Get full additional information
condition_list = df['conditions'].to_list()
condition = torch.zeros(len(condition_list), dtype=torch.int64)
for i, c in enumerate(set(condition_list)):
    condition[np.array(condition_list) == c] = int(i)
condition = one_hot(condition)

is_holiday = one_hot(torch.tensor(df['is_holiday'].to_numpy(), dtype=torch.int64))
weak_day=one_hot(torch.tensor(df['weak_day'].to_numpy(), dtype=torch.int64))
x_additional = torch.concat(
        [torch.from_numpy(np.stack([df['temp'].to_numpy(), df['cloudcover'].to_numpy()]).T), condition, is_holiday, weak_day],
        axis=1)

# Label data
y = torch.from_numpy(df['distance_2_home'].to_numpy() < 250)

#Subsample data
t_stamp = df['date'].to_numpy()
n_days = math.ceil(t_stamp[-1] - t_stamp[0]) #Number of days in data
seq_size = 24 * 60
x_input = torch.zeros(n_days, seq_size, x_traj.shape[1])
x_input_additional = torch.zeros(n_days, seq_size, x_additional.shape[1])
target = -torch.ones(n_days, seq_size)
t_start = math.floor(t_stamp[0])
i = 0
t = t_start
inc = 1 / seq_size
for b in range(n_days):
    for s in range(seq_size):
        t = t_start + b + inc * s
        written = False
        while not written and i < len(t_stamp):
            if t_stamp[i] > t:
                break
            else:
                x_input[b, s, :] = x_traj[i]
                x_input_additional[b, s, :] = x_additional[i]
                target[b, s] = float(y[i])
                written = True
                while t_stamp[i] <= t:
                    i += 1
                    if i >= len(t_stamp):
                        break

#Save data
torch.save(dict(x_input=x_input,x_input_additional=x_input_additional,target=target),DATA_PATH + '/user_000.pt')