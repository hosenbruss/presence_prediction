import csv
import codecs
import urllib.request
import urllib.error
import sys
from packages.crawler.weather.login_credentials import get_api_key
import pandas as pd
import io
from copy import copy

QUERRY_INTERVAL = 3600e-5


def get_weather_frame(df):
    frames = []
    time_passed = float('inf')
    last_time = 0.0
    for df_idx, df_row in df.iterrows():
        new_time = df_row['date']
        time_passed += new_time - last_time

        if time_passed >= QUERRY_INTERVAL:
            time_passed = 0.0
            BaseURL = 'https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/'
            ApiKey = get_api_key()
            # UnitGroup sets the units of the output - us or metric
            UnitGroup = 'metric'

            # Location for the weather data
            Location = str(df_row['lat']) + ',' + str(df_row['long'])  # '38.9697,-77.385' #'Washington,DC'

            # Optional start and end dates
            # If nothing is specified, the forecast is retrieved.
            # If start date only is specified, a single historical or forecast day will be retrieved
            # If both start and and end date are specified, a date range will be retrieved
            StartDate = df_row['datestr'] + 'T' + df_row['timestr']  # ''
            EndDate = ''
            # The code requests a start and end date in the form YYYY-MM-DD, for example 2020-03-26 is the 26th March, 2020.

            # JSON or CSV
            # JSON format supports daily, hourly, current conditions, weather alerts and events in a single JSON package
            # CSV format requires an 'include' parameter below to indicate which table section is required
            ContentType = "csv"

            # include sections
            # values include days,hours,current,alerts
            Include = "current"

            # basic query including location
            ApiQuery = BaseURL + Location

            # append the start and end date if present
            if (len(StartDate)):
                ApiQuery += "/" + StartDate
                if (len(EndDate)):
                    ApiQuery += "/" + EndDate

            # Url is completed. Now add query parameters (could be passed as GET or POST)
            ApiQuery += "?"

            # append each parameter as necessary
            if (len(UnitGroup)):
                ApiQuery += "&unitGroup=" + UnitGroup

            if (len(ContentType)):
                ApiQuery += "&contentType=" + ContentType

            if (len(Include)):
                ApiQuery += "&include=" + Include

            ApiQuery += "&key=" + ApiKey

            print(' - Running query URL: ', ApiQuery)
            print()

            try:
                CSVBytes = urllib.request.urlopen(ApiQuery)
            except urllib.error.HTTPError as e:
                ErrorInfo = e.read().decode()
                print('Error code: ', e.code, ErrorInfo)
                sys.exit()
            except  urllib.error.URLError as e:
                ErrorInfo = e.read().decode()
                print('Error code: ', e.code, ErrorInfo)
                sys.exit()

            # Parse the results as CSV
            CSVText = csv.reader(codecs.iterdecode(CSVBytes, 'utf-8'), delimiter=',')

            # f = open('weather_data.csv', 'w')

            f = io.StringIO()
            writer = csv.writer(f)
            for row in CSVText:
                writer.writerow(row)

            cur_weather_df = pd.read_csv(io.StringIO(f.getvalue()))

        last_time = df_row['date']
        frames.append(copy(cur_weather_df))
    print('done')
    weather_df = pd.concat(frames)
    return weather_df