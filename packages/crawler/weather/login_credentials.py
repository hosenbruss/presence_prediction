from packages.utils.paths import API_KEY_VC_PATH

def get_api_key():
    from packages.crawler.weather.api_key import APIKEY
    if APIKEY == '':
        APIKEY = input("Please enter API Key for weather.visualcrossing.com: ")
        with open(API_KEY_VC_PATH, 'w') as f:
            f.write('APIKEY=' + '\'' + APIKEY + '\'')

    return APIKEY