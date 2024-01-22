import torch
import numpy as np
import pandas as pd
import requests
import os
import json
import datetime

from string import Template
from torch.utils.data import TensorDataset

from .crawler.date.load_holiday_data import get_date_frame
from .crawler.interest_point.load_ip_data import get_ip_frame



class data_processing_util:
    test_mode = False
    user_id_columns = ["internal_user_id", "webhook_user_id", "webhook_home_id"]
    user_file_path = "data/users/ids.txt"
    env_var_name= "user_ids"
    urls = [f'https://rl.green-convenience.com/api/v1/positions/convert/${user_id_columns[1]}/${user_id_columns[2]}',
            f"https://rl.green-convenience.com/api/v1/positions/preprocess/${user_id_columns[1]}/${user_id_columns[2]}"]

    @staticmethod
    def get_all_users():
        # if no user IDs are found, replace them by reading from file system
        if os.environ.get(data_processing_util.env_var_name) == None and data_processing_util.test_mode == True:
            all_users_from_file = pd.read_csv(data_processing_util.user_file_path, names=data_processing_util.user_id_columns, comment="#")
            os.environ[data_processing_util.env_var_name] = all_users_from_file.to_json()

        #all_users = pd.json_normalize(json.loads(os.environ['user_ids']))
        all_users = pd.DataFrame(json.loads(os.environ['user_ids']))
    
        return all_users

    @staticmethod
    def get_user_by_id(id):
        all_users = data_processing_util.get_all_users()
        found_user = all_users.loc[all_users[data_processing_util.user_id_columns[0]] == id]

        if len(found_user) != 1:
            raise ValueError("Error occured while trying to retrieve user for given ID. Either the given user is not present or the collection of users is malformed.")

        return found_user
    
    @staticmethod
    def load_user_data(user_id, home_id):
        # Get data from database
        text_data = "["
        for index, url in enumerate(data_processing_util.urls):
            url = Template(url).safe_substitute({data_processing_util.user_id_columns[1]: user_id, data_processing_util.user_id_columns[2]: home_id})

            response = requests.get(url)

            # Check if the request was successful
            if response.status_code == 200:
                text_data += response.text + ("," if index < (len(data_processing_util.urls) -1) else "")
            else:
                raise RuntimeError(f"Failed to retrieve data from the URL. Status code: {response.status_code}")
                return None

        text_data += "]"    

        return text_data



    @staticmethod
    def process_user(home_coordinate, user_data, min_time="08:00:00", max_time="20:45:00", time_steps=15, home_cutoff=500, interpolation='ffill', extrapolate_to="now", week_days={0,1,2,3,4,5}, min_date=None, max_date=None, extra_days=0, validation_split_percentage=0, generate_location=True, generate_weather=False, normalize=False, cluster_count=0) -> tuple[TensorDataset]:
        r"""Processes a given users data. Expects at least the users home coordinates as a JSON key-value-pair and the users relative locations in JSON list of key-value-pairs. Returns a training set and optionally a validation set of processed data.
    
        Args:
            home_coordinate (string): 
                The users home coordinates as a string for latitude and longitude.
            user_data (list[dict]): 
                A list of dicts providing 'coordinate' and 'timestamp' keys for a sequence of the users relative locations.
            min_time (time or string): 
                Defines the beginning of the daily schedule, which is enforced for every day. Missing data is interpolated/extrapolated and surplus data is discarded. This should not include times that are never present in the input data.
            max_time (time or string): 
                Defines the beginning of the daily schedule, which is enforced for every day. Missing data is interpolated/extrapolated and surplus data is discarded. This should not include times that are never present in the input data.
            time_steps (int):
                Defines the time between data points. Must match the input data.
            home_cutoff: 
                Defines at which relative distance from his home the user is considered to be at home.
            interpolation: 
                Defines the interpolation method to be used. Supports 'ffill' (forward fill), 'linear' and None.
            extrapolate_to: 
                Defines up to which point the location data should be extrapolated. Supports 'now' to extrapolate to current datetime, 'last' to extrapolate to the last day and time in the set and None. Uses the same method that is used for interpolation and requires interpolation to be active.
            week_days:
                A zero based list of week-day indices. The given weekdays are included in the dataset, the remaining ones are dropped. This should not include days that are missing in the input data.
            min_date (date or string): 
                The output will be truncated at the given date. Does not affect interpolation/extrapolation. This may be used for effiency in some cases or for testing purposes. 
            max_date (date or string): 
                The output will be truncated at the given date. Does not affect interpolation/extrapolation. This may be used for effiency in some cases or for testing purposes.
            extra_days (int):
                The output will be lengthend by the given amount of days. This can be used to add additional 'future known' information, which some models may use. 
            validation_split_percentage: 
                Float number between 0 and 99 which indicates how much of the labeled data should be reserved for the validation set. If set to 0, then no validation set is created and all data is used for the training set.
            generate_location: 
                (Not implemented yet). Wether location data should be included in the final dataset. Can be used to train a model that only captures seasonality, which does not depend on current location data at prediction time.
            generate_weather:
                (Not implemented yet). Wether weather data should be included in the final dataset.
            normalize:
                (Not implemented yet). Wether location data should be normalized.
            cluster_count: 
                (Not implemented). A number higher than 0 will create additional data by automatically calculating cluster centers and distances to these centers at every time step. This is currently not supported as it introduces vast amounts of randomness during prediction time.
            

        Returns:
            [TensorDataset, TensorDataset]: Returns a training TensorDataset and optionally a validation TensorDataset. If there is no validation split, the latter is replaced with None.
        """
        
        # process params
        if type(max_date) == str: max_date = datetime.date.fromisoformat(max_date)
        elif type(max_date) == datetime.datetime: max_date = max_date.date()
        elif type(max_date) != datetime.date and max_date != None: raise ValueError("Invalid date format.")

        if type(min_date) == str: min_date = datetime.date.fromisoformat(min_date)
        elif type(min_date) == datetime.datetime: min_date = min_date.date()
        elif type(min_date) != datetime.date and min_date != None: raise ValueError("Invalid date format.")

        if type(max_time) == str: max_time = datetime.time.fromisoformat(max_time)
        elif type(max_time) == datetime.datetime: max_time = max_time.time()
        elif max_time == None: max_time = datetime.time.fromisoformat("23:59:00")
        elif type(max_time) != datetime.time: raise ValueError("Invalid time format.")
        
        if type(min_time) == str: min_time = datetime.time.fromisoformat(min_time)
        elif type(min_time) == datetime.datetime: min_time = min_time.time()
        elif min_time == None: min_time = datetime.time.fromisoformat("00:00:00")
        elif type(min_time) != datetime.time: raise ValueError("Invalid time format.")

        if validation_split_percentage == None: validation_split_percentage = 0

        if generate_weather == True: raise NotImplementedError("Weather data is currently not supported.")
        if cluster_count > 0: raise NotImplementedError("Clustering of POIs is currently not supported as the amount of randomness induced by it represents too much noise.")
        if interpolation != None and interpolation != "ffill" and interpolation != "linear": raise ValueError("Only 'ffill' or 'linear' interpolation or no interpolation is supported.")
        if type(week_days) != set or max(week_days) > 6 or min(week_days) < 0: raise ValueError("Invalid set of week days.")
        if type(validation_split_percentage) != int or validation_split_percentage > 99 or validation_split_percentage < 0: raise ValueError("Validation split percentage must be between 0 and 99")
        if interpolation != None and type(extrapolate_to) != str and extrapolate_to not in ("now", "last", "none"): raise ValueError("Extrapolation supports variants 'now' to extrapolate to current datetime, 'last' to extrapolate to the end of the last day and 'none' to disable extrapolation. Interpolation needs to be enabled.") 
        if extrapolate_to == "now" and max_date != None: raise ValueError("Can not use max_date parameter and extrapolate_to='now' at the same time as extrapolation sets max date implicitly.")

        # drop originally empty values
        main_df = pd.DataFrame(user_data).dropna(subset=['coordinate'])

        # convert the timestamp field to a datetime object and a string for get_date_frame
        main_df['datetime'] = pd.to_datetime(main_df['timestamp'], unit='ms').dt.round(f'{time_steps}min')
        
        # drop duplicates
        main_df.drop_duplicates(subset='datetime', keep='first', inplace=True)

        # --- restrict or expand used days and time slots --- 
        # Calculate the earliest and latest dates in the DataFrame
        dataset_earliest_date = main_df['datetime'].min().date()
        dataset_latest_date = main_df['datetime'].max().date()
        used_earlist_date = dataset_earliest_date
        used_latest_date = dataset_latest_date
        # use explicitly given dates instead if possible
        if min_date != None: used_earlist_date = min_date
        if max_date != None: used_latest_date = max_date
        # potentially expand further if used latest date is still before current date
        if extrapolate_to == 'now':
            current_datetime = datetime.datetime.now() 
            if current_datetime.date() > used_latest_date: used_latest_date = current_datetime.date()
        # add extra days (used for shift-based models)
        if extra_days != None:
            used_latest_date = used_latest_date + datetime.timedelta(days=extra_days)

        #print(f"Producing data up to {used_latest_date}.")

        
        # assume time is always explicitly given or implictly set to maximum time range in a day
        used_min_time = min_time
        used_max_time = max_time

        # Create a new datetime range with 15-minute intervals
        time_range = pd.date_range(start=str(used_earlist_date) + " " + str(used_min_time), end=str(used_latest_date) + " " + str(used_max_time), freq=f'{time_steps}T')

        # Create a new DataFrame with the datetime range
        new_df = pd.DataFrame({'datetime': time_range})

        # Merge (outer join) the new DataFrame with the original DataFrame on "timestamp"
        df = pd.merge(main_df, new_df, on='datetime', how='outer')

        # Sort the DataFrame by "timestamp" if needed
        df.sort_values(by='datetime', inplace=True)

        # Reset the index if needed
        df.reset_index(drop=True, inplace=True)

        # drop dates and times outside of desired time frames
        df = df[df['datetime'].dt.date <= used_latest_date]
        df = df[df['datetime'].dt.date >= used_earlist_date]
        df = df[df['datetime'].dt.time <= used_max_time] 
        df = df[df['datetime'].dt.time >= used_min_time]

        # drop unwanted weekdays
        df = df[df['datetime'].dt.weekday.isin(week_days)] 

        # calculate amount of resulting time slots in a day. Used later to transform tensor into 3D.
        n_days = df['datetime'].dt.date.nunique()
        n_slots = int(df.shape[0] / n_days)

        extrapolated_days = 0
        # interpolate coordinates
        if interpolation != None: 
            interpolation_area = "inside"
            if extrapolate_to == "last":
                interpolation_area = None # doesn't limit pandas interpolation area, effectively including "inside" (interpolation) and "outside" (extrapolation)
            elif extrapolate_to == "now":
                last_data_index = df['coordinate'].last_valid_index()
                latest_data_datetime = df['datetime'][last_data_index]
                current_datetime = datetime.datetime.now()
                if latest_data_datetime < current_datetime: 
                    current_datetime += datetime.timedelta(hours = 2)
                    desired_latest_time_slot_index = max(                           
                        df[df["datetime"] < current_datetime].index   
                    )

                    #print(f"Extrapolating from {df.at[last_data_index, 'coordinate']} at {df.at[last_data_index, 'datetime']}")
                    #print(f"Extrapolating to   {df.at[desired_latest_time_slot_index, 'coordinate']} at {df.at[desired_latest_time_slot_index, 'datetime']}")

                    # if there is no data in the last slot, copy last available coordinates before interpolation to change interpolation area
                    if pd.isna(df.loc[desired_latest_time_slot_index, 'coordinate']):
                        df.at[desired_latest_time_slot_index, 'coordinate'] = df.at[last_data_index, 'coordinate']
            df['coordinate'].interpolate(interpolation, limit_direction='forward', limit_area=interpolation_area, inplace=True)

        # generate lat/long fields
        df[['lat', 'long']] = df['coordinate'].apply(lambda x: pd.Series(x, dtype='float64'))

        date_df = get_date_frame(df)
        #df.drop('datestr', axis=1, inplace=True) # only needed for above func

        # TODO Old: Define kmeans hyper param
        ip_df = get_ip_frame(df, home_coordinate, n_clusters=cluster_count, spherical_dist=False)

        # TODO weather - ignores weather for now (needs exact location not only relative map)
        df = pd.concat([df.reset_index(drop=True),
                        ip_df.reset_index(drop=True),
                        # weather_df.reset_index(drop=True),
                        date_df.reset_index(drop=True)], axis=1)

        # TODO: Old TODOS:
        # - "zero padding of data"?
        # - Ensure "timestamp" column is in datetime format
        # df['timestamp'] = pd.to_datetime(df['timestamp'])

        # Get full trajectory information
        x_traj_list = [
            df['lat'].to_numpy(),
            df['long'].to_numpy(),
            df['distance_2_home'].to_numpy()]

        # TODO Old: Define kmeans hyper param
        for i in range(cluster_count):
            x_traj_list.append(df['distance_2_ip_' + str(i)].to_numpy())
        x_traj = torch.from_numpy(np.stack(x_traj_list).T).float()

        # TODO include this for weather
        # Get full additional information
        # condition_list = df['conditions'].to_list()
        # condition = torch.zeros(len(condition_list), dtype=torch.int64)
        # for i, c in enumerate(set(condition_list)):
        #     condition[np.array(condition_list) == c] = int(i)
        # condition = one_hot(condition)

        is_holiday_np = np.array(df['is_holiday'].to_numpy(), dtype='float')
        is_holiday_values = torch.nn.functional.one_hot(torch.tensor(is_holiday_np[~np.isnan(is_holiday_np)], dtype=torch.int64), 2).float()
        is_holiday = torch.full((is_holiday_np.shape[0], is_holiday_values.shape[1]), torch.nan)
        is_holiday[torch.tensor(~np.isnan(is_holiday_np))] = is_holiday_values
        weak_day_np = np.array(df['weak_day'].to_numpy(), dtype='float')
        weak_day_values = torch.nn.functional.one_hot(torch.tensor(weak_day_np[~np.isnan(weak_day_np)], dtype=torch.int64), 7).float()
        weak_day = torch.full((weak_day_np.shape[0], weak_day_values.shape[1]), torch.nan)
        weak_day[torch.tensor(~np.isnan(weak_day_np))] = weak_day_values
        
        #date_str_np = np.array(df['timestamp'], dtype='int')
        #date_str = torch.full(date_str_np.shape[0], torch.nan)
        #date_str = torch.tensor(date_str_np, dtype=torch.int)
        #date_str = date_str.unsqueeze(1)

        x_additional = torch.concat(
                [
                    # torch.from_numpy(np.stack([df['temp'].to_numpy(), df['cloudcover'].to_numpy()]).T),
                    # condition,
                    #date_str,
                    is_holiday,
                    weak_day],
                axis=1)
        
        # Label data
        distance_2_home_np = df['distance_2_home'].to_numpy()
        y = torch.from_numpy(np.where(np.isnan(distance_2_home_np), np.nan, distance_2_home_np < home_cutoff)).float()

        if len(x_traj) != (n_days * n_slots) or len(x_additional) != (n_days * n_slots):
            raise RuntimeError("Sanity check for data processing failed.")

        x_input = x_traj.view(n_days, n_slots, -1)
        x_input_additional = x_additional.view(n_days, n_slots, -1)
        target = y.view(n_days, n_slots, -1)
        target = target.contiguous()

        x_input = x_input.nan_to_num().contiguous()
        x_input_additional = x_input_additional.nan_to_num().contiguous()

        if validation_split_percentage > 0:
            def compute_day_threshold(target, train_val_rat=(1-(validation_split_percentage/100))):
                num_t_slots = (~target.isnan()).sum(axis=1)[:, 0]
                is_containig_val = torch.cumsum(num_t_slots, 0) >= train_val_rat * (~target.isnan()).sum()
                day_threshold = torch.nonzero(is_containig_val).squeeze()[0]
                return day_threshold

            day_threshold=compute_day_threshold(target)
            

            x_train=x_input[:day_threshold]
            x_train_add=x_input_additional[:day_threshold]
            target_train=target[:day_threshold,...,0]
            training_data = TensorDataset(x_train, x_train_add, target_train) 

            x_val=x_input[day_threshold:]
            x_val_add=x_input_additional[day_threshold:]
            target_val=target[day_threshold:,...,0] # TODO: Why this syntax?
            validation_data = TensorDataset(x_val, x_val_add, target_val) 
            
            return [training_data, validation_data]
        else:
            training_data = TensorDataset(x_input, x_input_additional, target[:, ..., 0]) 
            return [training_data, None]
    
    @staticmethod
    def generate_dataset_metrics(dataset) -> dict:
        new_metrics = dict()
        
        # output training data stats
        new_metrics["samples"] = len(dataset)
        new_metrics["unlabeled"] = torch.isnan(dataset.tensors[-1])
        new_metrics["labeled_count"] = np.count_nonzero(~new_metrics["unlabeled"])
        new_metrics["unlabeled_count"] = np.count_nonzero(new_metrics["unlabeled"])
        new_metrics["total_label_fields_count"] = new_metrics["labeled_count"]  + new_metrics["unlabeled_count"] 
        new_metrics["positive_labeled"] = dataset.tensors[-1] == 1
        new_metrics["positive_count"] = np.count_nonzero(new_metrics["positive_labeled"])

        return new_metrics
    
    @staticmethod
    def interpret_shift_string(shift_string):
        if type(shift_string) is str:
            if str.count(shift_string, ":") > 0:
                shift_string = str.split(shift_string, ":")
                return (int(shift_string[0]), int(shift_string[1]))
            else:
                return (int(shift_string), 0)
        elif type(shift_string) is tuple:
            return shift_string
        elif type(shift_string) is int:
            return (shift_string, 0)
        elif shift_string == None:
            return None
        else:
            raise ValueError("Invalid shift string has been provided.")

