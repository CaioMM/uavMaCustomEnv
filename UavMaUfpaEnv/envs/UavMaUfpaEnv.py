from typing import Optional, Dict
import numpy as np
import pandas as pd
import gymnasium as gym
import os
from shapely.geometry import Polygon, Point
from pettingzoo import ParallelEnv
import functools

# Import utilities
from UavUfpaEnv.Utils.checkPlaces import checkTrees, checkBuildings
from UavUfpaEnv.Utils.UAV import UAV

class UavMaUfpaEnv(ParallelEnv):
    """
    Multi-Agent RL Environment for UAV-assisted LoRa Networks using RLlib.
    
    Based on: "Energy-Efficient Flying LoRa Gateways: A Multi-Agent 
    Reinforcement Learning Approach" (Ahmed et al.)
    
    Each UAV is an independent agent that controls:
    - Movement (discrete grid actions)
    - SF, TP, BW parameters for its associated endnodes
    """
    metadata = {'render_modes': ['human', 'matplotlib'], 'render_fps': 5}
    
    def __init__(self, 
                 num_uavs: int = 2,
                 num_endnodes: int = 7,
                 max_episode_steps: int = 100,
                 grid_size: int = 10,
                 lambda_max: int = 10,          # Maximum endnodes per UAV
                 circuit_power: float = 0.1,    # Circuit power consumption in Watts
                 min_uav_distance: int = 5,     # Minimum distance between UAVs in grid units
                 proximity_penalty_weight: float = 1.0,    # Weight for proximity in reward calculation
                 coverage_reward_weight: float = 1.0,
                 seed: int = None,
                 debug: bool = False,
                 evaluate_mode: bool = False,
                 render_mode: Optional[str] = None,
                 verbose: bool = False
                ):
        super().__init__()

        self.possible_agents = [f'uav_{i}' for i in range(num_uavs)]
        self.agents = self.possible_agents.copy()

        # Load attributes
        self.checkTrees = checkTrees
        self.checkBuildings = checkBuildings
        self.seed = seed
        self.render_mode = render_mode
        self.grid_size = grid_size
        self.step_count = 0
        self.max_episode_steps = max_episode_steps
        self.debug = debug
        self.verbose = verbose
        self.evaluate_mode = evaluate_mode
        self.lambda_max = lambda_max
        self.circuit_power = circuit_power
        self.min_uav_distance = min_uav_distance
        self.proximity_penalty_weight = proximity_penalty_weight
        self.coverage_reward_weight = coverage_reward_weight
        self.reset_called = False

        # Load tree, building and UFPA coord data from CSV files
        base_dir = os.path.join(os.path.dirname(__file__), '..', 'Utils', 'files')
        tree_path = os.path.join(base_dir, 'regioes_arborizadas.csv')
        building_path = os.path.join(base_dir, 'regioes_predios.csv')
        coord_path = os.path.join(base_dir, 'coord_ufpa.csv')
        self.tree_zones = pd.read_csv(tree_path, delimiter=';')
        self.building_zones = pd.read_csv(building_path, delimiter=';')
        self.ufpa_coords = pd.read_csv(coord_path, delimiter=';')

        # Define max and min latitudes and longitudes for normalization
        self.min_lat = self.ufpa_coords['latitude'].min()
        self.max_lat = self.ufpa_coords['latitude'].max()
        self.min_lon = self.ufpa_coords['longitude'].min()
        self.max_lon = self.ufpa_coords['longitude'].max()
        self.min_height = 6    # Minimum UAV height in meters
        self.max_height = 60   # Maximum UAV height in meters

        self.ufpa_coords_Polygon = Polygon(zip(self.ufpa_coords['longitude'],
                                               self.ufpa_coords['latitude']
                                              )
                                          )

        # Load bus and boat routes
        bus_route_path = os.path.join(base_dir, 'rota_circular.txt')
        boat_route_path = os.path.join(base_dir, 'rota_barco.txt')
        self.bus_route = pd.read_csv(bus_route_path, delimiter=",", float_precision='high')
        self.boat_route = pd.read_csv(boat_route_path, delimiter=",", float_precision='high')

        # create grid bins for discretization
        self.lat_bins = np.linspace(self.min_lat, self.max_lat, grid_size + 1)
        self.lon_bins = np.linspace(self.min_lon, self.max_lon, grid_size + 1)

        # Define the payloads for different SFs according to the AU915 standard
        self.sf_characteristics = {7: (222, -7.5),
                                   8: (222, -10), 
                                   9: (115, -12.5), 
                                   10: (51, -15), 
                                   11: (51, -17.5), 
                                   12: (51, -20)
                                   }
        
        # Communication parameters
        self.tp_values = [2, 5, 8, 11, 14]  # in dBm
        self.bw_values = [125, 250, 500]  # in kHz
        self.sfs = list(self.sf_characteristics.keys())

        # Define endnodes with their positions and payloads
        self.endnodes = {
            "eletroposto_ginasio":  {"pos": (-1.4736035365632592, -48.4555888215636  ),   "payload": 125, "max_sf": None, 'current_sf': None, 'current_tp': None, 'current_bw': None, 'gridId': None},
            "eletroposto_ceamazon": {"pos": (-1.466981859031962,  -48.446686534925924),   "payload": 125, "max_sf": None, 'current_sf': None, 'current_tp': None, 'current_bw': None, 'gridId': None},
            "sistema_fotovoltaico": {"pos": (-1.4665669280981273, -48.44658024036278 ),   "payload": 53,  "max_sf": None, 'current_sf': None, 'current_tp': None, 'current_bw': None, 'gridId': None},
            "sitema_baterias":      {"pos": (-1.4665945646623229, -48.44647746474021 ),   "payload": 53,  "max_sf": None, 'current_sf': None, 'current_tp': None, 'current_bw': None, 'gridId': None},
            "bus01":                {"pos": (None, None),   "payload": 23, "max_sf": None, 'current_sf': None, 'current_tp': None, 'current_bw': None, 'gridId': None},
            "bus02":                {"pos": (None, None),   "payload": 23, "max_sf": None, 'current_sf': None, 'current_tp': None, 'current_bw': None, 'gridId': None},
            "boat":                 {"pos": (None, None),   "payload": 23, "max_sf": None, 'current_sf': None, 'current_tp': None, 'current_bw': None, 'gridId': None}
        }
        self.endnode_name = list(self.endnodes.keys())

        # Create a random generator with the provided seed
        rng = np.random.default_rng(self.seed)

        # Pre-sample bus positions
        self._bus_positions  = [self.bus_route.values[rng.choice(self.bus_route.values.shape[0])]
                               for _ in range(5000)]
        self._boat_positions = [self.boat_route.values[rng.choice(self.boat_route.values.shape[0])]
                                 for _ in range(5000)]
        self._mobile_position_idx = 0
        self.reverse = 0

        bus01_sample, bus02_sample, boat_sample = self._get_next_mobile_positions()

        self.endnodes['bus01']['pos'] = (bus01_sample[1], bus01_sample[0])
        self.endnodes['bus02']['pos'] = (bus02_sample[1], bus02_sample[0])
        self.endnodes['boat']['pos'] = (boat_sample[1], boat_sample[0])
        
        # Set max SF for each endnode based on payload
        for nameNode, data in self.endnodes.items():
            allowed_sfs = [sf for sf, max_p in self.sf_characteristics.items() if max_p[0] >= data["payload"]]
            data['max_sf'] = max(allowed_sfs)
            data['gridId'] = self.coord_to_grid_id(data['pos'][0], data['pos'][1], name=nameNode)

        if self.debug:
            print(f'Endnodes Initialized: \n {self.endnodes}')

        self.num_uavs = num_uavs

        # Initialize grid information
        self.grid_info = self.get_grid_info()
        self.valid_spawn_positions = self.grid_info['valid_cells_zone']
        
        # Create UAVs with communication parameters
        self.uavs = [UAV.createUav(np_random=rng, env=self) for _ in range(num_uavs)]

        if self.debug:
            print('UAVs Initialized:')
            for uav in self.uavs:
                print(uav.__print__())

        self.uav_positions = np.zeros((self.num_uavs, 2))
        self.snr_matrix = np.zeros((self.num_uavs, len(self.endnodes)))
        self.uav_params = np.zeros((self.num_uavs, 3))

        # get initial parameters
        for uav_idx in range(self.num_uavs):
            self.uav_params[uav_idx, 0] = (self.uavs[uav_idx].sf - 7) / (12 - 7)  # SF normalized between 0 and 1
            self.uav_params[uav_idx, 1] = (self.uavs[uav_idx].tp - min(self.tp_values)) / (max(self.tp_values) - min(self.tp_values))  # TP normalized
            self.uav_params[uav_idx, 2] = ([125, 250, 500].index(self.uavs[uav_idx].bw)) / 2

            self.snr_matrix[uav_idx] = np.array(list(self.uavs[uav_idx].snr.values()))

            row, col = self.grid_id_to_row_col(self.uavs[uav_idx].grid_id)
            norm_row = row / (self.grid_size - 1)
            norm_col = col / (self.grid_size - 1)
            self.uav_positions[uav_idx, :] = np.array([norm_row, norm_col])

        # After UAV and endnode initialization, make initial associations
        associations, _, _ = self._associate_endnodes_to_uavs()
        self._apply_uav_parameters_to_endnodes(associations)

        # --- Define Action Space (MARL) ---
        # Each UAV has 4 discrete actions [movement, TP, SF, BW]
        self.movement_actions = {
            0: 'north',   # Move north
            1: 'south',   # Move south
            2: 'east',    # Move east
            3: 'west',    # Move west
            4: 'hover'   # Hover
        }

        # Action space per UAV: MultiDiscrete([5, 6, 5, 3])
        # self.action_space = {}
        # for i in range(self.num_uavs):
        #     self.action_space[self.possible_agents[i]] = gym.spaces.MultiDiscrete([
        #         len(self.movement_actions), 
        #         len(self.sf_characteristics), 
        #         len(self.tp_values),
        #         len(self.bw_values)]
        #     )

        # self.observation_space = {}
        # for i in range(self.num_uavs):
        #     self.observation_space[self.possible_agents[i]] = gym.spaces.Dict(
        #         {
        #         "uav_positions": gym.spaces.Box(low=0, high=1, shape=(int(num_uavs * 2),), dtype=np.float32),
        #         # Endnode positions (static + mobile) - normalized
        #         "endnode_positions": gym.spaces.Box(low=0, high=1, shape=(int(len(self.endnodes) * 2),), dtype=np.float32),
        #         # SNR matrix (UAVs x Endnodes)
        #         "snr": gym.spaces.Box(low=0, high=1, shape=(int(len(self.endnodes)),), dtype=np.float32),
        #         # Coverage status (binary: covered/not covered per endnode)
        #         "coverage_status": gym.spaces.Box(low=0, high=1, shape=(len(self.endnodes),), dtype=np.float32),
        #         # Shared coverage status (binary: covered/not covered per endnode by any UAV)
        #         "shared_coverage_status": gym.spaces.Box(low=0, high=1, shape=(len(self.endnodes),), dtype=np.float32),
        #         # Per-UAV observation (for decentralized actors)
        #         "uav_param": gym.spaces.Box(low=0, high=1, shape=(3,), dtype=np.float32)  # [tp, sf, bw] normalized
        #         }
        #     )
        
        if self.debug:
            print(f'Environment initialized with {self.num_uavs} UAVs, grid {self.grid_size}x{self.grid_size}')
            # print(f'Action space: {self.action_space}')
            print(f'Lambda_max (max endnodes per UAV): {self.lambda_max}')

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        # gymnasium spaces are defined and documented here: https://gymnasium.farama.org/api/spaces/
        observation_space = {}
        for i in range(self.num_uavs):
            observation_space[self.possible_agents[i]] = gym.spaces.Dict(
                {
                "uav_positions": gym.spaces.Box(low=0, high=1, shape=(int(self.num_uavs * 2),), dtype=np.float32),
                # Endnode positions (static + mobile) - normalized
                "endnode_positions": gym.spaces.Box(low=0, high=1, shape=(int(len(self.endnodes) * 2),), dtype=np.float32),
                # SNR matrix (UAVs x Endnodes)
                "snr": gym.spaces.Box(low=0, high=1, shape=(int(len(self.endnodes)),), dtype=np.float32),
                # Coverage status (binary: covered/not covered per endnode)
                "coverage_status": gym.spaces.Box(low=0, high=1, shape=(len(self.endnodes),), dtype=np.float32),
                # Shared coverage status (binary: covered/not covered per endnode by any UAV)
                "shared_coverage_status": gym.spaces.Box(low=0, high=1, shape=(len(self.endnodes),), dtype=np.float32),
                # Per-UAV observation (for decentralized actors)
                "uav_param": gym.spaces.Box(low=0, high=1, shape=(3,), dtype=np.float32)  # [tp, sf, bw] normalized
                }
            )
        return observation_space
    
    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        action_space = {}
        for i in range(self.num_uavs):
            action_space[self.possible_agents[i]] = gym.spaces.MultiDiscrete([
                len(self.movement_actions), 
                len(self.sf_characteristics), 
                len(self.tp_values),
                len(self.bw_values)]
            )
        return action_space[agent]


    def _get_next_mobile_positions(self, rng=None):
        """
        Get next pre-computed mobile positions using round-robin.
        """
        if self._mobile_position_idx >= len(self._bus_positions):
            self._mobile_position_idx = 0

        if rng is not None and self._mobile_position_idx == 0:
            self._mobile_position_idx = rng.integers(len(self._bus_positions))

        idx = self._mobile_position_idx
        
        bus01_sample = self._bus_positions[idx]
        bus02_sample = self._bus_positions[(idx + 1) % len(self._bus_positions)]
        boat_sample = self._boat_positions[idx]
        
        self._mobile_position_idx += 1
        
        return bus01_sample, bus02_sample, boat_sample

    def get_grid_info(self):
        """
        Get information about the grid structure.
        
        Returns:
            dict: Grid information including valid cells, boundaries and zone types.
        """
        valid_cells = []
        cell_centers = []
        valid_cells_zone = []  # List of tuples (grid_id, zone_type) where zone_type: 0-tree, 1-building, 2-other

        for i in range(len(self.lat_bins)-1):
            for j in range(len(self.lon_bins)-1):
                center_lat = (self.lat_bins[i] + self.lat_bins[i+1]) / 2
                center_lon = (self.lon_bins[j] + self.lon_bins[j+1]) / 2
                position = Point(center_lon, center_lat)
                # Check if center is within UFPA boundary
                if self.ufpa_coords_Polygon.contains(position):
                    grid_id = i * (len(self.lon_bins)-1) + j
                    valid_cells.append(grid_id)
                    cell_centers.append((center_lat, center_lon))

                    valid_cells_zone.append((center_lat, center_lon, grid_id))
        
        return {
            'valid_cells': valid_cells,
            'valid_cells_zone': valid_cells_zone,
            'cell_centers': cell_centers,
            'total_cells': (len(self.lat_bins)-1) * (len(self.lon_bins)-1),
            'total_valid_cells': len(valid_cells),
            'lat_bins': self.lat_bins,
            'lon_bins': self.lon_bins
        }
    
    def coord_to_grid_id(self, lat, lon, name=None):
        """
        Convert latitude/longitude coordinates to grid cell ID.
        
        Args:
            lat: Latitude coordinate
            lon: Longitude coordinate
            
        Returns:
            int: Grid cell ID, or -1 if outside valid area
        """
        # Find which bin the coordinates fall into
        lat_idx = np.digitize(lat, self.lat_bins) - 1
        lon_idx = np.digitize(lon, self.lon_bins) - 1
        
        # Check bounds
        if ((lat_idx < 0) or (lat_idx >= len(self.lat_bins)-1) or (lon_idx < 0) or (lon_idx >= len(self.lon_bins)-1)) and name not in ['bus01', 'bus02', 'boat']:
            if name is None:
                print(f'here1 {name}')
            return -1
            
        grid_id = lat_idx * (len(self.lon_bins)-1) + lon_idx
        
        # Check if the cell center is within UFPA boundary
        center_lat = (self.lat_bins[lat_idx] + self.lat_bins[lat_idx+1]) / 2
        center_lon = (self.lon_bins[lon_idx] + self.lon_bins[lon_idx+1]) / 2

        if self.ufpa_coords_Polygon.contains(Point(center_lon, center_lat)) or name in ['bus01', 'bus02', 'boat']:
            return grid_id
        else:
            print('here2')
            return -1
        
    def grid_id_to_coord(self, grid_id):
        """
        Convert grid cell ID to center coordinates.
        
        Args:
            grid_id: Grid cell ID
            
        Returns:
            tuple: (latitude, longitude) of cell center
        """
        cols = len(self.lon_bins) - 1
        
        lat_idx = grid_id // cols
        lon_idx = grid_id % cols
        
        center_lat = (self.lat_bins[lat_idx] + self.lat_bins[lat_idx+1]) / 2
        center_lon = (self.lon_bins[lon_idx] + self.lon_bins[lon_idx+1]) / 2
        
        return center_lat, center_lon

    def grid_id_to_row_col(self, grid_id):
        """
        Convert grid cell ID to row, column coordinates.
        
        Args:
            grid_id: Grid cell ID
            
        Returns:
            tuple: (row, col) coordinates
        """
        cols = len(self.lon_bins) - 1  # Number of columns
        
        row = grid_id // cols
        col = grid_id % cols
        
        return row, col
    
    def row_col_to_grid_id(self, row, col):
        """
        Convert row, column coordinates to grid cell ID.
        
        Args:
            row: Row index
            col: Column index
        Returns:
            int: Grid cell ID
        cols = len(self.lon_bins) - 1  # Number of columns
        """
        return row * (len(self.lon_bins) - 1) + col
    
    def get_adjacent_cells(self, grid_id, action_name):
        """
        Get valid adjacent grid cells for movement.
        
        Args:
            grid_id: Current grid cell ID
            
        Returns:
            new_grid_id: int
            bool: True if movement is valid, False otherwise
        """
        cols = len(self.lon_bins) - 1
        rows = len(self.lat_bins) - 1
        
        lat_idx = grid_id // cols
        lon_idx = grid_id % cols

        if action_name not in ['north', 'south', 'east', 'west']:
            raise ValueError(f"Invalid action_name: {action_name}")
        # print(f'Action name: {action_name}')
        if action_name == 'north':    
            # North (increase lat_idx)
            if lat_idx < rows - 1:
                north_id = (lat_idx + 1) * cols + lon_idx
                center_lat, center_lon = self.grid_id_to_coord(north_id)
                if self.ufpa_coords_Polygon.contains(Point(center_lon, center_lat)):
                    return north_id, True
                else:
                    return north_id, False
            else:
                # Trying to move north from last lat_idx return current position and invalid
                return grid_id, False
        
        if action_name == 'south':
            # South (decrease lat_idx)
            if lat_idx > 0:
                south_id = (lat_idx - 1) * cols + lon_idx
                center_lat, center_lon = self.grid_id_to_coord(south_id)
                if self.ufpa_coords_Polygon.contains(Point(center_lon, center_lat)):
                    return south_id, True
                else:
                    return south_id, False
            else:
                # Trying to move south from lat_idx 0 return current position and invalid
                return grid_id, False

        if action_name == 'east':
            # East (increase lon_idx)
            if lon_idx < cols - 1:
                east_id = lat_idx * cols + (lon_idx + 1)
                center_lat, center_lon = self.grid_id_to_coord(east_id)
                if self.ufpa_coords_Polygon.contains(Point(center_lon, center_lat)):
                    return east_id, True
                else:
                    return east_id, False
            else:
                # Trying to move east from last lon_idx return current position and invalid
                return grid_id, False
        
        if action_name == 'west':
            # West (decrease lon_idx)
            print(f'lon_idx: {lon_idx}')
            if lon_idx > 0:
                west_id = lat_idx * cols + (lon_idx - 1)
                center_lat, center_lon = self.grid_id_to_coord(west_id)
                if self.ufpa_coords_Polygon.contains(Point(center_lon, center_lat)):
                    return west_id, True
                else:
                    return west_id, False
            else:
                # Trying to move west from lon_idx 0 return current position and invalid
                return grid_id, False

    def _associate_endnodes_to_uavs(self):
        """
        One-to-many matching algorithm for endnodes-to-UAV association.
        Uses SNR as utility function with quota constraint (lambda_max)

        IMPORTANT: In LoRa, SFs are orthogonal! A UAV can only receive from endnodes
        using the SAME SF that the UAV is configured to listen on.

        Returns:
            association: {uav_idx: [endnode_idx, ...]}
            endnode_to_uav: {endnode_idx: uav_idx}
            coverage_metrics: {
                'coverage_matrix': np.ndarray (num_uavs x num_endnodes) bool,
                'total_coverage': float,
                'shared_coverage': float
            }
        """
        coverage_matrix = np.zeros((self.num_uavs, len(self.endnodes)), dtype=bool)
        shared_coverage = np.zeros(len(self.endnodes), dtype=bool)

        # Initialize association structures
        associations = {uav_idx: [] for uav_idx in range(self.num_uavs)}
        endnode_to_uav = {}

        # Greedy matching: prioritize endnodes with High SNR first
        endnodes_indices = list(range(len(self.endnodes)))
        endnodes_indices.sort(key=lambda idx: np.max(self.snr_matrix[:, idx]), reverse=True)
        endnode_key_list = list(self.endnodes.keys())

        for endnode_idx in endnodes_indices:
            snr_values = self.snr_matrix[:, endnode_idx]
            node_name  = endnode_key_list[endnode_idx]
            node_max_sf = self.endnodes[node_name]['max_sf']

            # Find UAVs that can receive this endnode
            candidate_uavs = []
            for u_idx in range(self.num_uavs):
                # Check quota
                if len(associations[u_idx]) >= self.lambda_max:
                    continue
                
                # Get UAV's configured SF
                uav_sf = self.uavs[u_idx].sf
                
                if uav_sf > node_max_sf:
                    continue  # UAV cannot receive this endnode max SF too low or payload too high for UAV SF

                assigned_sf = uav_sf # Since uav_sf <= node_max_sf
                
                # Check SNR threshold for this SF
                threshold = self.sf_characteristics[assigned_sf][1]
                if snr_values[u_idx] >= threshold:
                    coverage_matrix[u_idx, endnode_idx] = True
                    # This UAV can receive this endnode!
                    if self.debug:
                        print(f'Endnode {node_name} (max SF {node_max_sf}) can be associated with UAV {u_idx} (SF {uav_sf}) with SNR {snr_values[u_idx]} >= threshold {threshold}')
                    candidate_uavs.append((u_idx, snr_values[u_idx]))
            
            if candidate_uavs:
                # Associate with best SNR UAV
                best_uav = max(candidate_uavs, key=lambda x: x[1])[0]
                associations[best_uav].append(endnode_idx)
                endnode_to_uav[endnode_idx] = best_uav
                

        # Update uav associations
        for uav_idx, endnode_list in associations.items():
            self.uavs[uav_idx].associated_endnodes = endnode_list

        # Calculate coverage metrics
        total_coverage = np.sum((np.sum(coverage_matrix, axis=0) > 0))/len(self.endnodes)
        shared_coverage = np.sum((np.sum(coverage_matrix, axis=0) > 1))/len(self.endnodes)
        coverage_metrics = {
            'coverage_matrix': coverage_matrix,
            'total_coverage': total_coverage,
            'shared_coverage': shared_coverage
        }

        # print(f'Associations: {associations}')
        return associations, endnode_to_uav, coverage_metrics

    def _apply_uav_parameters_to_endnodes(self, associations: Dict[int, list[int]]):
        """
        Apply each UAV's communication parameters to its associated endnodes.
        Respects payload constraints (max_sf).

        CRITICAL: In LoRa, the UAV's configured SF determines what it can receive.
        - If UAV SF = 10 and endnode max_sf = 8, endnode gets SF=8
        - BUT the UAV configured for SF=10 CANNOT receive SF=8 transmissions
        - This is already handled in the association step (such endnodes won't be associated)
        
        This function only applies parameters to endnodes that ARE associated,
        meaning SF compatibility is already guaranteed.
        """

        # First, reset all endnodes to indicate no coverage
        for _, node_data in self.endnodes.items():
            node_data['current_sf'] = None
            node_data['current_tp'] = None
            node_data['current_bw'] = None
            node_data['associated_uav'] = None

        # Apply UAV parameters to associated endnodes
        for uav_idx, endnode_indices in associations.items():
            uav_sf = self.uavs[uav_idx].sf
            uav_tp = self.uavs[uav_idx].tp
            uav_bw = self.uavs[uav_idx].bw

            for endnode_idx in endnode_indices:
                endnode_max_sf = self.endnodes[self.endnode_name[endnode_idx]]['max_sf']

                if uav_sf > endnode_max_sf:
                    # This should not happen due to prior checks
                    raise ValueError(f"SF mismatch during parameter application for endnode {self.endnode_name[endnode_idx]} and UAV {uav_idx}. \
                                     \nUAV SF: {uav_sf}, Endnode max SF: {endnode_max_sf}")
                
                assigned_sf = uav_sf

                # Apply parameters
                self.endnodes[self.endnode_name[endnode_idx]]['current_sf'] = assigned_sf
                self.endnodes[self.endnode_name[endnode_idx]]['current_tp'] = uav_tp
                self.endnodes[self.endnode_name[endnode_idx]]['current_bw'] = uav_bw
                self.endnodes[self.endnode_name[endnode_idx]]['associated_uav'] = uav_idx

    def _calculate_energy_efficiency(self) -> tuple[np.ndarray, float]:
        """
        Calculate energy efficiency per UAV based on
        Equations (5) and (10) from Energy-Efficient Flying LoRa Gateways: 
        A Multi-Agent Reinforcement Learning Approach.

        Only endnodes with matching SF to their associated UAV contribute!


        Returns:
            individual_rewards: np array of shape (num_uavs,)
            global_reward: sum of all UAV rewards
        
        """
        rewards = np.zeros(self.num_uavs)

        for uav_idx, uav in enumerate(self.uavs):
            associated_endnodes = uav.associated_endnodes

            if len(associated_endnodes) == 0:
                rewards[uav_idx] = 0 # Penalty for not covering any endnode
                continue

            total_data_rate = 0.0
            total_power = 0.0

            for endnode_idx in associated_endnodes:
                endnode_name = list(self.endnodes.keys())[endnode_idx]
                endnode_data = self.endnodes[endnode_name]

                # Check if endnode is covered
                if endnode_data['current_sf'] is None:
                    if self.debug:
                        print(f'Endnode {endnode_name} not covered (no SF)')
                    # Not covered
                    continue

                current_sf = endnode_data['current_sf']
                threshold_snr = self.sf_characteristics[current_sf][1]

                # Get SNR from this UAV to this endnode
                snr_db = self.snr_matrix[uav_idx, endnode_idx]

                # Check if covered
                if snr_db < threshold_snr:
                    if self.debug:
                        print(f'Endnode {endnode_name} not covered (SNR {snr_db} < threshold {threshold_snr})')
                    continue  # No coverage, skip

                # Calculate interference from other endnodes on same SF
                interference_linear = 0.0
                for interfering_idx in range(len(self.endnodes)):
                    if interfering_idx == endnode_idx:
                        continue  # Skip self

                    interfering_name = list(self.endnodes.keys())[interfering_idx]
                    interfering_sf = self.endnodes[interfering_name]['current_sf']

                    # Only consider nodes that are covered
                    if interfering_sf is None:
                        continue  # Not covered
                    
                    # Co-channel interference
                    if interfering_sf == current_sf:
                        interfering_threshold = self.sf_characteristics[interfering_sf][1]
                        if self.snr_matrix[uav_idx, interfering_idx] >= interfering_threshold:
                            interference_linear += 10 ** (self.snr_matrix[uav_idx, interfering_idx] / 10)
                
                snr_linear = 10 ** (snr_db / 10)
                # Calculate SINR (Eq. 3)
                sinr_linear = snr_linear / (interference_linear + 1)
                # sinr_db = 10 * np.log10(sinr_linear)

                # Check coverage with SINR
                # if sinr_db < threshold_snr:
                #     if self.debug:
                #         print(f'Endnode {endnode_name} not covered (SINR {sinr_db} < threshold {threshold_snr})')
                #     continue  # No coverage, skip

                # For energy efficiency calculation, only consider endnodes with matching SF
                if current_sf != uav.sf:
                    print(f'SF mismatch for endnode {endnode_name} and UAV {uav_idx}, skipping contribution')
                    # SF mismatch, no contribution
                    continue

                # Calculate data rate (Eq. 4 - Shannon-Hartley Theorem)
                W = endnode_data['current_bw'] * 1000  # Convert kHz to Hz
                data_rate = W * np.log2(1 + sinr_linear)  # in bps

                # Convert TP from dBm to Watts
                Ptx_watts = (10 ** (endnode_data['current_tp'] / 10)) / 1000

                total_data_rate += data_rate
                total_power += Ptx_watts

            # Energy efficiency (Eq. 5) for this UAV
            if total_power > 0:
                rewards[uav_idx] = total_data_rate / (total_power + self.circuit_power)
            else:
                rewards[uav_idx] = 0  # Penalty for zero power consumption

        global_reward = np.sum(rewards)

        return rewards, global_reward

    def _get_uav_distances(self):
        """
        Get distances between all UAV pairs for debugging/monitoring.
        
        Returns:
            list: List of tuples (uav1_idx, uav2_idx, grid_distance)
        """
        distances = []
        for i, uav1 in enumerate(self.uavs):
            for j, uav2 in enumerate(self.uavs[i+1:], start=i+1):
                if i == j:
                    continue
                grid1_row, grid1_col = self.grid_id_to_row_col(uav1.grid_id)
                grid2_row, grid2_col = self.grid_id_to_row_col(uav2.grid_id)
                # Manhattan distance
                grid_distance = abs(grid1_row - grid2_row) + abs(grid1_col - grid2_col)
                distances.append((i, j, grid_distance))
        return distances
    
    def _calculate_proximity_penalty(self):
        """
        Calculate penalty for UAVs being too close to each other.
        
        Returns:
            float: Negative penalty value (0 or negative)
            np.ndarray: Array of distances between UAVs
        """
        if self.num_uavs <= 1:
            return (0.0, np.array([0],dtype=int))  # No penalty with single UAV

        penalty = 0.0
        
        distances = [] # (uav1_idx, uav2_idx, grid_distance)
        for i, uav1 in enumerate(self.uavs):
            for j, uav2 in enumerate(self.uavs[i+1:], start=i+1):
                if i == j:
                    continue
                # Calculate grid distance between UAVs
                grid1_row, grid1_col = self.grid_id_to_row_col(uav1.grid_id)
                grid2_row, grid2_col = self.grid_id_to_row_col(uav2.grid_id)
                
                # Manhattan distance in grid cells
                grid_distance = abs(grid1_row - grid2_row) + abs(grid1_col - grid2_col)
                distances.append((i, j, grid_distance))
                
                # Apply penalties based on distance
                if grid_distance == 0:
                    # Same cell (should never happen due to collision detection)
                    penalty -= 10.0
                elif grid_distance == 1:
                    # Adjacent cells - strong penalty
                    penalty -= 5.0
                elif grid_distance == 2:
                    # Two cells apart - medium penalty
                    penalty -= 1.0
                elif grid_distance < self.min_uav_distance:
                    # Within minimum distance - small penalty
                    penalty -= 0.5
                # No penalty for distance >= min_uav_distance

        return penalty, np.array(distances, dtype=int)

    def _update_uav_snr(self, uav_idx: int) -> None:
        """Recalculate and persist SNR predictions for a single UAV."""
        uav = self.uavs[uav_idx]
        uav.snr = uav.calculateSnr(
            uav.height,
            Point(uav.longitude, uav.latitude),
            self.endnodes
        )
        self.snr_matrix[uav_idx, :] = np.array(list(uav.snr.values()))

    def _mobility_nodes(self):
        """
        Function to move buses and boat through their routes
        """
        # Move bus01
        # find the idx of the current bus position in self.bus_route
        lat, lon = self.endnodes['bus01']['pos']
        bus_idx01 = np.where(
            (self.bus_route['latitude'] ==  lat) &
            (self.bus_route['longitude'] ==  lon)
        )[0]
        if len(bus_idx01) > 0:
            bus_idx01 = bus_idx01[0]
            if bus_idx01 + 25 >= len(self.bus_route.values):
                bus_idx01 = 0
                lon, lat = self.bus_route.values[bus_idx01]
            else:
                lon, lat = self.bus_route.values[bus_idx01 + 25]
            self.endnodes['bus01']['pos'] = (lat, lon)
            self.endnodes['bus01']['gridId'] = self.coord_to_grid_id(lat, lon, name='bus01')
        else:
            raise ValueError('Position not found')
        
        # Move bus 02
        lat, lon = self.endnodes['bus02']['pos']
        bus_idx02 = np.where(
            (self.bus_route['latitude'] ==  lat) &
            (self.bus_route['longitude'] ==  lon)
        )[0]
        if len(bus_idx02) > 0:
            bus_idx02 = bus_idx02[0]
            if bus_idx02 + 25 >= len(self.bus_route.values):
                bus_idx02 = 0
                lon, lat = self.bus_route.values[bus_idx02]
            else:
                lon, lat = self.bus_route.values[bus_idx02 + 25]
            self.endnodes['bus02']['pos'] = (lat, lon)
            self.endnodes['bus02']['gridId'] = self.coord_to_grid_id(lat, lon, name='bus02')
        else:
            raise ValueError('Position not found')

        # Move boat
        lat, lon = self.endnodes['boat']['pos']
        boat_idx = np.where(
            (self.boat_route['latitude'] == lat) &
            (self.boat_route['longitude'] == lon)
        )[0]
        if len(boat_idx) > 0:
            boat_idx = boat_idx[0]
            if boat_idx + 25 >= len(self.boat_route.values):
                self.reverse = 1
            elif boat_idx - 25 <= 0:
                self.reverse = 0
        else:
            raise ValueError('Position not found')
        
        if not self.reverse:
            lon, lat = self.boat_route.values[boat_idx + 25]
        else:
            lon, lat = self.boat_route.values[boat_idx - 25]

        self.endnodes['boat']['pos'] = (lat, lon)
        self.endnodes['boat']['gridId'] = self.coord_to_grid_id(lat, lon, name='boat')
        # Print the current idx and the new position for boat and buses
        # print(f"Boat idx: {boat_idx}, position: {self.endnodes['boat']['pos']}")
        # print(f"Bus01 idx: {bus_idx01}, position: {self.endnodes['bus01']['pos']}")
        # print(f"Bus02 idx: {bus_idx02}, position: {self.endnodes['bus02']['pos']}")
    
    def _get_obs(self):
        """
        Get observation for all agents.

        Returns:
            dict: Observation with agent position and network mean SNR.
        """
        snrMin = -21  # dB
        snrMax = 20   # dB

        # Endnode positions, SFs and coverage status
        endnode_positions = np.zeros((len(self.endnodes), 2))
        coverage_status = np.zeros((len(self.endnodes),))
        shared_coverage_status = np.zeros((len(self.endnodes),))

        for idx, (_, nodeData) in enumerate(self.endnodes.items()):
            endnode_positions[idx, 0] = (nodeData['pos'][0] - self.min_lat) / (self.max_lat - self.min_lat)
            endnode_positions[idx, 1] = (nodeData['pos'][1] - self.min_lon) / (self.max_lon - self.min_lon)
            
            current_sf = nodeData['current_sf'] if nodeData['current_sf'] is not None else nodeData['max_sf']

            associated_uav = nodeData.get('associated_uav')
            if nodeData['current_sf'] is None or associated_uav is None:
                coverage_status[idx] = 0.0  # Not covered
                continue

            threshold_db = self.sf_characteristics[current_sf][1]
            snr_db = self.snr_matrix[associated_uav, idx]

            if snr_db < threshold_db:
                coverage_status[idx] = 0.0
                continue

            # snr_linear = 10 ** (snr_db / 10)
            # interference_linear = 0.0
            # for interfering_idx, interfering_name in enumerate(self.endnode_name):
            #     if interfering_idx == idx:
            #         continue
            #     interfering_sf = self.endnodes[interfering_name]['current_sf']
            #     if interfering_sf is None or interfering_sf != current_sf:
            #         continue

            #     interfering_threshold_db = self.sf_characteristics[interfering_sf][1]
            #     interfering_snr_db = self.snr_matrix[associated_uav, interfering_idx]
            #     if interfering_snr_db >= interfering_threshold_db:
            #         interference_linear += 10 ** (interfering_snr_db / 10)

            # sinr_linear = snr_linear / (interference_linear + 1)
            # threshold_linear = 10 ** (threshold_db / 10)
            # if sinr_linear < threshold_linear:
            #     print(f'Endnode {self.endnode_name[idx]} not covered in obs (SINR {10 * np.log10(sinr_linear)} < threshold {threshold_db})')
            #     coverage_status[idx] = 0.0
            #     continue

            coverage_status[idx] = 1.0

            if np.sum(self.snr_matrix[:, idx] >= threshold_db) > 1:
                shared_coverage_status[idx] = 1.0  # covered by more than one UAV

        # Normalize SNR values between -21 dB and 20 dB
        snr_matrix_norm = (self.snr_matrix - snrMin) / (snrMax - snrMin)
        snr_matrix_norm = np.clip(snr_matrix_norm, 0, 1)

        if self.debug:
            print(f'UAV Positions (normalized): {self.uav_positions} | shape: {self.uav_positions.flatten().shape}')
            print(f'UAV sfs: {(self.uav_params[:,0].flatten() * (12 - 7)) + 7} | shape: {self.uav_params[:,0].flatten().shape}')
            print(f'Endnode Positions (normalized): {endnode_positions.flatten()} | shape: {endnode_positions.flatten().shape}')
            print(f'SNR Matrix: {self.snr_matrix} | shape: {self.snr_matrix.flatten().shape}')
            print(f'Coverage Status: {coverage_status.flatten()} | shape: {coverage_status.flatten().shape}')
            # Print UAV params denormalized
            denorm_tps = (self.uav_params[:,1] * (max(self.tp_values) - min(self.tp_values))) + min(self.tp_values)
            denorm_sfs = (self.uav_params[:,0] * (12 - 7)) + 7
            denorm_bws = (self.uav_params[:,2] * 2)  # index to bw
            print(f'UAV Params: TP: {denorm_tps}, SF: {denorm_sfs}, BW index: {denorm_bws}')
        
        obs = {}
        for i in range(len(self.agents)):
            obs[self.agents[i]] = {
                "uav_positions": self.uav_positions.flatten().astype(np.float32),
                "endnode_positions": endnode_positions.flatten().astype(np.float32),
                "snr": snr_matrix_norm[i, :].flatten().astype(np.float32),
                "coverage_status": coverage_status.flatten().astype(np.float32),
                "shared_coverage_status": shared_coverage_status.flatten().astype(np.float32),
                "uav_param": self.uav_params[i, :].flatten().astype(np.float32)
            }
            
        return obs
        # return {
        #     "uav_positions": self.uav_positions.flatten().astype(np.float32),
        #     "endnode_positions": endnode_positions.flatten().astype(np.float32),
        #     "snr": snr_matrix_norm.flatten().astype(np.float32),
        #     "coverage_status": coverage_status.flatten().astype(np.float32),
        #     "shared_coverage_status": shared_coverage_status.flatten().astype(np.float32),
        #     "uav_param": self.uav_params.flatten().astype(np.float32)
        # }

    def _get_info(self, coverage_metrics=None, associations=None):
        """
        Returns additional information about the environment.

        Returns:
            dict: Information if UAV is in tree, build or other zone, the mean SNR not normalized and
                    the UAV position not normalized.
        """
        info = {agent_id: {} for agent_id in self.agents}
        if self.reset_called is True:
            individual_ee, global_ee = self._calculate_energy_efficiency()
            for uav_idx, agent_id in enumerate(self.agents):
                info[agent_id]['individual_ee'] = individual_ee[uav_idx]
                info[agent_id]['associations'] = associations[uav_idx]
            
            info['global_ee'] = global_ee
            info['total_coverage'] = coverage_metrics['total_coverage']
            info['coverage_shared_fraction'] = coverage_metrics['shared_coverage']
            info['coverage_matrix'] = coverage_metrics['coverage_matrix']
        return info
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """
        Start a new episode.

        Args:
            seed: Random seed for reproducible episodes.
            options: Additional configurations

        Returns:
            tuple: (observation, info) for the initial state.
        """
        self.reset_called = True
        if seed is not None:
            self.seed = seed

        rng = np.random.default_rng(self.seed)

        self.agents = self.possible_agents.copy()
        self.step_count = 0
        self._mobile_position_idx = 0
        self.reverse = 0

        # Reset mobile endnode positions   
        bus01_sample, bus02_sample, boat_sample = self._get_next_mobile_positions(rng=rng)
        self.endnodes['bus01']['pos'] = (bus01_sample[1], bus01_sample[0])
        self.endnodes['bus02']['pos'] = (bus02_sample[1], bus02_sample[0])
        self.endnodes['boat']['pos'] = (boat_sample[1], boat_sample[0])
        self.endnodes['bus01']['gridId'] = self.coord_to_grid_id(self.endnodes['bus01']['pos'][0], self.endnodes['bus01']['pos'][1], name='bus01')
        self.endnodes['bus02']['gridId'] = self.coord_to_grid_id(self.endnodes['bus02']['pos'][0], self.endnodes['bus02']['pos'][1], name='bus02')
        self.endnodes['boat']['gridId'] = self.coord_to_grid_id(self.endnodes['boat']['pos'][0], self.endnodes['boat']['pos'][1], name='boat')

        # Reset UAV positions
        if hasattr(self, 'uavs') and len(self.uavs) == self.num_uavs:
            # Reuse existing UAV instances
            # Select random valid spawn positions without replacement
            selected_positions = rng.choice(len(self.valid_spawn_positions), 
                                            size=self.num_uavs, 
                                            replace=False)
            
            for uav_idx, uav in enumerate(self.uavs):
                pos_idx = selected_positions[uav_idx]
                lat, lon, grid_id = self.valid_spawn_positions[pos_idx]

                # update UAV position
                uav.latitude = lat
                uav.longitude = lon
                uav.grid_id = grid_id
                uav.height = 25  # Forcing max height for grid-based placement

                uav.sf = 7
                uav.tp = 14
                uav.bw = 125
                uav.associated_endnodes = []

                # Recalculate SNR predictions for the refreshed position
                self._update_uav_snr(uav_idx)

                row, col = self.grid_id_to_row_col(self.uavs[uav_idx].grid_id)    
                norm_row = row / (self.grid_size - 1)
                norm_col = col / (self.grid_size - 1)
                self.uav_positions[uav_idx, :] = np.array([norm_row, norm_col])

                self.uav_params[uav_idx, 0] = (self.uavs[uav_idx].sf - 7) / (12 - 7)  # SF normalized between 0 and 1
                self.uav_params[uav_idx, 1] = (self.uavs[uav_idx].tp - min(self.tp_values)) / (max(self.tp_values) - min(self.tp_values))  # TP normalized
                self.uav_params[uav_idx, 2] = ([125, 250, 500].index(self.uavs[uav_idx].bw)) / 2

        # associate endnodes to UAVs based on initial positions
        associations, _, coverage_metrics = self._associate_endnodes_to_uavs()
        self._apply_uav_parameters_to_endnodes(associations)
        
        observation = self._get_obs()
        info = self._get_info(coverage_metrics=coverage_metrics, associations=associations)
        self.reset_called = False
        return observation, info

    def step(self, actions):
        """
        Execute one timestep with multi-agent actions.
        
        Args:
            actions: dict of actions for each UAV
                    Format: [uav0_move, uav0_sf, uav0_tp, uav0_bw, 
                             uav1_move, uav1_sf, uav1_tp, uav1_bw, ...]
        
        Returns:
            observation, reward, done, truncated, info
        """
        assert actions is not None, "Actions cannot be None"
        assert isinstance(actions, dict), "Actions must be provided as a dictionary"

        self._mobility_nodes()

        self.step_count += 1
        truncations  = {agent: self.step_count >= self.max_episode_steps for agent in self.agents}
        terminateds  = {agent: False for agent in self.agents}
        rewards      = {agent: 0.0 for agent in self.agents}

        collision_detected = False

        for uav_idx, agent_id in enumerate(actions):
            agent_actions = actions[agent_id]
            print(f'Agent {agent_id} actions: {agent_actions}')

            move_action, sf_idx, tp_idx, bw_idx = agent_actions
            print(f'  Move: {self.movement_actions[move_action]}, SF: {self.sfs[sf_idx]}, TP: {self.tp_values[tp_idx]}, BW: {self.bw_values[bw_idx]}')

            # update UAV communication parameters
            if (self.uavs[uav_idx].sf != self.sfs[sf_idx]):
                self.uavs[uav_idx].sf = self.sfs[sf_idx]
            if (self.uavs[uav_idx].tp != self.tp_values[tp_idx]):
                self.uavs[uav_idx].tp = self.tp_values[tp_idx]
            if (self.uavs[uav_idx].bw != self.bw_values[bw_idx]):
                self.uavs[uav_idx].bw = self.bw_values[bw_idx]

            self.uav_params[uav_idx, 0] = (self.uavs[uav_idx].sf - 7) / (12 - 7)  # SF normalized between 0 and 1
            self.uav_params[uav_idx, 1] = (self.uavs[uav_idx].tp - min(self.tp_values)) / (max(self.tp_values) - min(self.tp_values))  # TP normalized
            self.uav_params[uav_idx, 2] = ([125, 250, 500].index(self.uavs[uav_idx].bw)) / 2

            # Process movement action
            if move_action == 4: # hover
                print(f'hover {self.uav_positions[uav_idx, :]}')
                continue  # No movement, skip
            else:
                print(f'moving from grid {self.uavs[uav_idx].grid_id}')
                action_name = self.movement_actions[move_action]
                new_grid_id, valid_move = self.get_adjacent_cells(self.uavs[uav_idx].grid_id, action_name)
                print(f'  New grid id: {new_grid_id}, valid move: {valid_move}')
                terminateds[agent_id] = not valid_move
                rewards[agent_id] = -10.0 if not valid_move else 0.0
                print(f'  UAV {uav_idx} moving {action_name} to grid {new_grid_id} (valid: {valid_move})')

                # check for collision with other UAVs
                collision = any(
                    other_uav.grid_id == new_grid_id
                    for other_uav in self.uavs if other_uav != self.uavs[uav_idx]
                )

                if collision:
                    collision_detected = True # collision will be handled after all UAVs processed
                    if self.debug:
                        print(f"Collision detected: UAV {uav_idx} at grid {new_grid_id}.")
                    
                # Move UAV
                new_lat, new_lon = self.grid_id_to_coord(new_grid_id)
                self.uavs[uav_idx].latitude = new_lat
                self.uavs[uav_idx].longitude = new_lon
                self.uavs[uav_idx].grid_id = new_grid_id

                row, col = self.grid_id_to_row_col(self.uavs[uav_idx].grid_id)    
                norm_row = row / (self.grid_size - 1)
                norm_col = col / (self.grid_size - 1)
                self.uav_positions[uav_idx, :] = np.array([norm_row, norm_col])

            self._update_uav_snr(uav_idx)

        if collision_detected:
            terminateds = {agent: True for agent in self.agents}
            rewards     = {agent: -10.0 for agent in self.agents}

        associations, _, coverage_metrics = self._associate_endnodes_to_uavs()
        flagAssociations = False
        for association in associations.values():
            if len(association) is None or len(association) == 0:
                flagAssociations = True
                break

        self._apply_uav_parameters_to_endnodes(associations)
        
        individual_ee, global_ee = self._calculate_energy_efficiency()
        print(f'Individual EE: {individual_ee}, Global EE: {global_ee}')
        observation = self._get_obs()
    
        coverage_fraction        = coverage_metrics['total_coverage']
        shared_coverage_fraction = coverage_metrics['shared_coverage']
        coverage_matrix          = coverage_metrics['coverage_matrix']

        # Add proximity penalty for spatial distribution
        # proximity_penalty, distances = self._calculate_proximity_penalty()

        if not collision_detected:
            rewards = {agent: individual_ee[idx]/1e7 for idx, agent in enumerate(self.agents)}
        
        # # Normalize for stable training
        # reward = global_ee / 1e7 if flagAssociations == False else (global_ee * 0.5) / 1e7

        observations = self._get_obs()
        info = self._get_info()
        info['individual_ee'] = individual_ee
        info['global_ee'] = global_ee
        info['associations'] = associations
        # info['uav_distances'] = distances
        # info['proximity_penalty'] = proximity_penalty
        info['total_coverage'] = coverage_fraction
        info['coverage_shared_fraction'] = shared_coverage_fraction
        info['coverage_matrix'] = coverage_matrix.astype(int)

        if self.render_mode is not None:
            print(f"Coverage: {info['total_coverage']} endnodes")
            print(f"Associations: {associations}")
            print(f"SNR Matrix:\n{self.snr_matrix}")
            self.render()

        # remove terminateds agents from the environment
        self.agents = [agent for agent in self.agents if not terminateds[agent] and not truncations[agent]]
        # return only infos for active agents
        # infos = {agent: infos[agent] for agent in infos.keys() if agent in self.agents}

        return observations, rewards, terminateds, truncations, info

    def render(self, show=True):
        """
        Render the environment using matplotlib (single window, updatable).
        """
        from UavUfpaEnv.Utils.matplotlib_render import render_environment_matplotlib
        # Create persistent figure/axes if not already present
        if not hasattr(self, '_mpl_fig') or not hasattr(self, '_mpl_ax'):
            import matplotlib.pyplot as plt
            plt.ion()
            self._mpl_fig, self._mpl_ax = plt.subplots(figsize=(10, 10))
            self._mpl_ax.set_title('UAV Environment' + str(self.step_count))
            # Set axis limits and store them as custom attributes for later use
            self._mpl_ax.set_xlim([self.min_lon, self.max_lon])
            self._mpl_ax.set_ylim([self.min_lat, self.max_lat])
            self._mpl_ax._custom_xlim = [self.min_lon, self.max_lon]
            self._mpl_ax._custom_ylim = [self.min_lat, self.max_lat]
        
        # Pass grid bins to the renderer
        grid_bins = (self.lat_bins, self.lon_bins)
        return render_environment_matplotlib(
            endnodes=self.endnodes,
            bus_route=self.bus_route,
            boat_route=self.boat_route,
            ufpa_coords=self.ufpa_coords,
            tree_zones=self.tree_zones,
            building_zones=self.building_zones,
            uavs=self.uavs,
            show=show,
            ax=self._mpl_ax,
            grid_bins=grid_bins
        )

