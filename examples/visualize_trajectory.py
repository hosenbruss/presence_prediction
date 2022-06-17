import pandas as pd
import plotly.express as px
from geolife_trajectories.load_geolife_data import get_geolife_frame

#Plot daily trajectories for usr 0
i=0
df = get_geolife_frame(start_idx=i, end_idx=i + 1)

#Show scatter plot of trajectories
fig = px.scatter_mapbox(df, lat="lat", lon="long",color='datestr')
fig.update_layout(mapbox_style="stamen-terrain", mapbox_zoom=10, margin={"r": 0, "t": 0, "l": 0, "b": 0})
fig.show()