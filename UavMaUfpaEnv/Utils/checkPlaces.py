from shapely.geometry import Polygon

def checkTrees(position, tree_zones):
    for identifier in tree_zones['ID'].unique():
        tree_zone =  tree_zones[tree_zones['ID'] == identifier]
        polygon_vertices = zip(tree_zone['longitude'], tree_zone['latitude'])
        polygon = Polygon(polygon_vertices)

        if polygon.contains(position):
            return True
    return False

def checkBuildings(position, building_zones):
    for identifier in building_zones['ID'].unique():
        building_zone =  building_zones[building_zones['ID'] == identifier]
        polygon_vertices = zip(building_zone['longitude'], building_zone['latitude'])
        polygon = Polygon(polygon_vertices)

        if polygon.contains(position):
            return True
    return False