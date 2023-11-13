import logging
from torch import nn, tensor, int64
import pandas as pd

#from ..data.prediction_test_empty import prediction_test_empty
#import torch

class tester:
    def __init__():
        return

    def before_init(self):
        return
    
    def after_init(self, presence_prediction):
        return
    
    def after_init(self, presence_prediction):
        return
    
    def after_training(self, presence_prediction):
        return
    

class unit_tests:
    def test_dates(self):
        time_range = pd.date_range(start=str("22.10.2023"), end=str("22.10.2023 23:59:00"), freq='15T')
        print(len(time_range))
        print(f"Time range A: from {time_range[0]} to {time_range[-2]}")
        for time in time_range:
            print(time)
        print(f"len {len(time_range)}")
        # Create a new DataFrame with the datetime range
        new_df = pd.DataFrame({'datetime': time_range})
        new_df = new_df[(new_df['datetime'].dt.hour >= 6)]
        #print(f"Time range B: from {new_df.loc[0, 'datetime']} to {new_df.loc[-1, 'datetime']}")
        print(f"Time range B: from {new_df.head(1)} to {new_df.tail(1)}")
        print(f"len {len(new_df)}")
        return
    
    def test_dp(self):
        test_obj = prediction_test_empty("24.10.2023")
        test_obj._process("2023-10-24")

    def test_one_hot(self):
        print("Intended:")
        print(nn.functional.one_hot(tensor([0,1,2,3,4,5,6], dtype=int64)).float())

        print("Actual:")
        print(nn.functional.one_hot(tensor([1,2,3,4,5,6], dtype=int64)).float())


        print("Holidays: ")
        print(nn.functional.one_hot(tensor([True, False], dtype=int64)).float())
    
tests = unit_tests()
#tests.test_dp()
tests.test_one_hot()
