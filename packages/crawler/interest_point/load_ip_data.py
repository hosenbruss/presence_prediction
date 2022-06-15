import pandas as pd
import numpy as np
from packages.utils.utils import spherical_dist
from sklearn.cluster import KMeans

N_CLUSTER = 10

HOME = [[39.99993, 116.3273],
        [39.98331, 116.3284],
        [39.92649, 116.3372]]


def get_ip_frame(df):
    x = np.stack([df['lat'].to_numpy(), df['long'].to_numpy()], axis=1)

    # TODO USE KMEANS on sphere
    kmeans = KMeans(n_clusters=N_CLUSTER).fit(x)
    distance_2_interst_points = spherical_dist(x[None], kmeans.cluster_centers_[:, None, :])
    interest_points = kmeans.cluster_centers_

    home = np.array(HOME[df['usr_idx'].to_numpy()[0]])
    distance_2_home = spherical_dist(x, home[None, :])

    data = dict()
    data['distance_2_home'] = distance_2_home
    for n in range(N_CLUSTER):
        data['distance_2_ip_' + str(n)] = distance_2_interst_points[n]

    ip_df = pd.DataFrame(data=data)
    ip_df['home_coordinates_lat'] = home[0]
    ip_df['home_coordinates_long'] = home[1]
    for n in range(N_CLUSTER):
        ip_df['ip_' + str(n) + '_coordinates_lat'] = interest_points[n, 0]
        ip_df['ip_' + str(n) + '_coordinates_long'] = interest_points[n, 1]

    return ip_df