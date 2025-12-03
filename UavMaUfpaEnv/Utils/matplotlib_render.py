import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import Point
import numpy as np

def render_environment_matplotlib(endnodes, bus_route, boat_route, ufpa_coords, tree_zones, building_zones, uavs, show=True, ax=None, grid_bins=None):
    """
    Render the UAV environment using matplotlib with optional grid overlay.
    
    Args:
        endnodes: Dictionary of endnode positions and data
        bus_route: DataFrame with bus route coordinates
        boat_route: DataFrame with boat route coordinates  
        ufpa_coords: DataFrame with UFPA boundary coordinates
        uavs: List of UAV objects
        show: Whether to display the plot
        ax: Matplotlib axis to use (if None, creates new)
        grid_bins: Tuple of (lat_bins, lon_bins) for grid overlay
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.set_title('UAV Environment')
    else:
        ax.clear()

    # Plot UFPA boundary
    ufpa_lats = ufpa_coords['latitude'].values
    ufpa_lons = ufpa_coords['longitude'].values
    ax.plot(ufpa_lons, ufpa_lats, 'r-', linewidth=2, label='UFPA Boundary')

    # Plot tree zones
    for identifier in tree_zones['ID'].unique():
        tree_zone = tree_zones[tree_zones['ID'] == identifier]
        polygon_vertices = list(zip(tree_zone['longitude'], tree_zone['latitude']))
        polygon = MplPolygon(polygon_vertices, closed=True, color='green', alpha=0.5, label='Tree Zone' if identifier == tree_zones['ID'].unique()[0] else "")
        ax.add_patch(polygon)
    
    # Plot building zones
    for identifier in building_zones['ID'].unique():
        building_zone = building_zones[building_zones['ID'] == identifier]
        polygon_vertices = list(zip(building_zone['longitude'], building_zone['latitude']))
        polygon = MplPolygon(polygon_vertices, closed=True, color='yellow', alpha=0.5, label='Building Zone' if identifier == building_zones['ID'].unique()[0] else "")
        ax.add_patch(polygon)

    # Plot grid if provided
    if grid_bins is not None:
        lat_bins, lon_bins = grid_bins

        # draw vertical lines
        for lon in lon_bins:
            ax.axvline(x=lon, color='lightgray', linestyle='--', alpha=0.7, linewidth=0.8)
        # draw horizontal lines
        for lat in lat_bins:
            ax.axhline(y=lat, color='lightgray', linestyle='--', alpha=0.7, linewidth=0.8)

        # # Add grid cell numbers
        for i in range(len(lat_bins)-1):
            for j in range(len(lon_bins)-1):
                center_lat = (lat_bins[i] + lat_bins[i+1]) / 2
                center_lon = (lon_bins[j] + lon_bins[j+1]) / 2
                
                # Check if center is within UFPA boundary
                from shapely.geometry import Polygon
                ufpa_polygon = Polygon(zip(ufpa_lons, ufpa_lats))
                if ufpa_polygon.contains(Point(center_lon, center_lat)):
                    grid_id = i * (len(lon_bins)-1) + j
                    ax.text(center_lon, center_lat, str(grid_id), 
                           ha='center', va='center', fontsize=8, 
                           bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    
    # Plot routes
    ax.plot(bus_route['longitude'], bus_route['latitude'], 'b-', label='Bus Route')
    ax.plot(boat_route['longitude'], boat_route['latitude'], 'b-', label='Boat Route')

    bus_label_added = False
    boat_label_added = False
    static_label_added = False

    # Plot endnodes
    for name, data in endnodes.items():
        if 'bus' in name:
            label = 'Bus Node' if not bus_label_added else ""
            ax.plot(data['pos'][1], data['pos'][0], 'o', markersize=14, color='orange', label=label)  # Bus nodes in orange circles
            bus_label_added = True
        elif 'boat' in name:
            label = 'Boat Node' if not boat_label_added else ""
            ax.plot(data['pos'][1], data['pos'][0], 'o', markersize=14, color='green', label=label)  # Boat nodes in green circles
            boat_label_added = True
        else:
            label = 'Static Node' if not static_label_added else ""
            ax.plot(data['pos'][1], data['pos'][0], 'o', markersize=14, color='black', label=label)  # Other nodes in black circles
            static_label_added = True

    uav_label_added = False
    # Plot UAVs
    for i, uav in enumerate(uavs):
        label = 'UAV' if not uav_label_added else ""
        ax.plot(uav.longitude, uav.latitude, 'mo', markersize=10, label=label)  # UAVs in magenta circles
        uav_label_added = True
        # Add UAV ID as text
        ax.text(uav.longitude, uav.latitude - 0.0005, f'UAV {i+1}', 
               ha='center', va='top', fontweight='bold')

        # Add UAV height as text
        ax.text(uav.longitude, uav.latitude + 0.0005, f'{uav.height}m', 
               ha='center', va='bottom', fontweight='bold')
    
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('UAV Environment with Grid')
    ax.grid(False)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    if hasattr(ax, '_custom_xlim') and hasattr(ax, '_custom_ylim'):
        ax.set_xlim(ax._custom_xlim)
        ax.set_ylim(ax._custom_ylim)
    
    if show:
        plt.tight_layout()
        plt.draw()
        plt.pause(0.1)

    return ax
