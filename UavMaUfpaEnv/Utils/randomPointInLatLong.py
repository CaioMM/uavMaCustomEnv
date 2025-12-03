import numpy as np
from shapely.geometry import Point, Polygon
def randomPointInLatLong(lat, lon, rng):
    """
    Function randomPointInLatLong
    This function generates a random point inside a polygon, given from lat and lon arrays.
    inputs:
    lat:  numpy array with latitude values
    lon:  numpy array with longitude values
    Output:
    position: A position (latitude,longitude) inside the perimeter delimited by lat, lon entries.
    """
    coord = list(zip(lon, lat))
    polygon = Polygon(coord)
    
    # generate random values inside the polygon
    while True:
        # generate random coordinates
        random_lat  = (np.max(lat) - np.min(lat)) * rng.random() + np.min(lat)
        random_lon = (np.max(lon) - np.min(lon)) * rng.random() + np.min(lon)

        position = Point(random_lon,random_lat)

        # verify if the coordinate is inside the polygon
        if polygon.contains(position):
            break

    return position