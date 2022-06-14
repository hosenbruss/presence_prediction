from packages.utils.paths import API_KEY_GMAPS_PATH

def get_api_key():
    from packages.crawler.googlemaps.api_key import APIKEY
    if APIKEY == '':
        APIKEY = input("Please enter API Key for googlemaps: ")
        with open(API_KEY_GMAPS_PATH, 'w') as f:
            f.write('APIKEY=' + '\'' + APIKEY + '\'')

    return APIKEY