from packages.crawler.weather.load_weather_data import get_weather_frame
from geolife_trajectories.load_geolife_data import get_geolife_frame
from geolife_trajectories.data_format import N_USERS
import pandas as pd
from packages.utils.paths import DATA_PATH
from packages.crawler.date.load_holiday_data import get_date_frame
from packages.crawler.interest_point.load_ip_data import get_ip_frame

#Script to create augmented data from csv geolife files
for i in range(N_USERS):
    geolife_df = get_geolife_frame(i, i + 1)
    ip_df=get_ip_frame(geolife_df)
    date_df=get_date_frame(geolife_df)
    weather_df=get_weather_frame(geolife_df)
    full_df = pd.concat([geolife_df.reset_index(drop=True),
                         ip_df.reset_index(drop=True),
                         weather_df.reset_index(drop=True),
                         date_df.reset_index(drop=True)], axis=1)
    full_df.to_csv(DATA_PATH+'/user_'+full_df['usr_folder'][0]+'.csv')