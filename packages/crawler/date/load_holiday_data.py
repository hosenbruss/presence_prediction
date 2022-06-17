import pandas as pd
import holidays
from datetime import datetime


def get_date_frame(df):
    """
    Loads corresponding date information from dataframe
    :param df: data frame containing a 'datestr' field
    :return: panda data frame with week-day and holiday information
    """
    # TODO Do not assume chinese but rather use gps data to infer country
    chinese_holidays = holidays.China()
    is_holiday = [date in chinese_holidays for date in df['datestr'].to_list()]
    weak_day = [datetime.fromisoformat(date).weekday() for date in df['datestr'].to_list()]
    date_df = pd.DataFrame(data=dict(weak_day=weak_day, is_holiday=is_holiday))

    return date_df