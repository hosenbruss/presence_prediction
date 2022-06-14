import pandas as pd
import googlemaps
from packages.crawler.googlemaps.login_credentials import get_api_key

#STUB
def get_adress_frame(df):
    gmaps = googlemaps.Client(key=get_api_key())
    raise NotImplementedError