import numpy as np
def distance2points(lat1,lon1,lat2,lon2):
    """
    Function to determine the distance between two points in meters through
    Haversine equation.
    Inputs:
    lat1, lon1: Coordinates from point one
    lat2, lon2: Coordinates from point two
    Output:
    distance: Distance between two points in meters.
    """
    radius = 6371000 # meters
    dLat   = ((lat1 * np.pi) / 180) - ((lat2 * np.pi) / 180)
    dLon   = ((lon1 * np.pi) / 180) - ((lon2 * np.pi) / 180)
    a      = np.sin(dLat / 2)**2 + np.cos((lat2 * np.pi) / 180) * np.cos((lat1 * np.pi) / 180) * np.sin(dLon / 2)**2
    c      = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distance = radius * c
    return distance