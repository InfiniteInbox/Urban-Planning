import requests 
import geopandas as gpd
import cityloss as cl
import pandas as pd
import io
import zipfile
# Add cancenus to import 
base_url = "https://ckan0.cf.opendata.inter.prod-toronto.ca"

url = base_url + "/api/3/action/package_show"

dataset_ids = ["ttc-routes-and-schedules", "toronto-centreline-tcl", "toronto-employment-survey-summary-tables", "cycling-network"]

data_links = {}


for ds_id in dataset_ids:
    params = {"id": ds_id}
    response = requests.get(url, params=params)
    data = response.json()
    resources = data["result"]["resources"]
    for resource in resources:
        form = resource["format"].lower()
        if ds_id == "ttc-routes-and-schedules" and form == "zip":
            found_resource = resource
        elif ds_id == "toronto-employment-survey-summary-tables" and form == "csv":
            found_resource = resource
        elif form in ["shp", "geojson"]:
            found_resource = resource
    if found_resource:
        data_links[ds_id] = found_resource["url"]
        print(found_resource["name"], found_resource["format"])
    else:
        print("uh oh")
print(data_links)

cycling_url = data_links["cycling-network"]
cycling_gdf = gpd.read_file(cycling_url)
print(cycling_gdf.head())

centreline_url = data_links["toronto-centreline-tcl"]
centreline_gdf = gpd.read_file(centreline_url)
print(centreline_gdf.head())

        
r = requests.get(data_links["ttc-routes-and-schedules"])
z = zipfile.ZipFile(io.BytesIO(r.content))

df_stops = pd.read_csv(z.open('stops.txt'))
print(df_stops.head())

df_stop_times = pd.read_csv(z.open('stop_times.txt'))
print(df_stop_times.head())

df_trips = pd.read_csv(z.open('trips.txt'))
print(df_trips.head())

df_routes = pd.read_csv(z.open('routes.txt'))
print(df_routes.head())

df_shapes = pd.read_csv(z.open('shapes.txt'))
print(df_shapes.head())