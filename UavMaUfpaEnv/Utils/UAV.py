from UavUfpaEnv.Utils.distance2points import distance2points
from shapely.geometry import Point
import numpy as np

class UAV:
    def __init__(self, height=0, latitude=0, longitude=0, snr=0):
        self.height = height
        self.latitude = latitude
        self.longitude = longitude
        self.snr = snr
        self.sf = 7
        self.tp = 14
        self.bw = 125
        self.associated_endnodes = None
        self.grid_id = None

    def __print__(self):
        return f"UAV(Position: ({self.latitude}, {self.longitude}), Height: {self.height}m, SNR: {self.snr}, Grid ID: {self.grid_id})"

    @staticmethod
    def createUav(np_random=None, env=None):
        """
        Creates a UAV with a random position within the UFPA perimeter and checks for obstacles.
        If the position is in a tree zone, sets height between 25 and 60 meters.
        """
        if np_random is not None:
            rng = np_random
        else:
            raise ValueError("np_random must be provided for random number generation.")
        
        valid_cells_zone = env.grid_info['valid_cells_zone']
        if valid_cells_zone:

            # Choose a random valid grid cell
            chosen_cell = rng.choice(valid_cells_zone)

            # Get the center coordinates of the chosen cell
            center_lat, center_lon = chosen_cell[0], chosen_cell[1]
            position = Point(center_lon, center_lat)                
            height = 25
                
            # Calculate SNR predictions
            uav = UAV(height=height, latitude=position.y, longitude=position.x)
            snr_predictions = uav.calculateSnr(height, position, env.endnodes)
            uav.snr = snr_predictions
            uav.grid_id = chosen_cell[2]

            # verify UAV positioning
            verify_grid_id = env.coord_to_grid_id(uav.latitude, uav.longitude)
            if verify_grid_id != chosen_cell[2]:
                raise ValueError(f"UAV grid_id mismatch: expected {chosen_cell[2]}, got {verify_grid_id}")
            return uav

        else:
            raise ValueError("No valid cells available for UAV placement.")
            
    def calculateSnr(self, height, position, endnodes):
        """
        Calculates SNR predictions for each endnode based on UAV height, position, and SF.
        Args:
            height: Height of the UAV in meters.
            position: Shapely Point object representing UAV position (longitude, latitude).
            endnodes: Dictionary of endnodes with their positions.
        
        Returns:
            Dictionary with endnode names as keys and SNR values as values.
        """
        Ptx_dBm  = self.tp          # Transmit power in dBm
        B        = self.bw * 1000   # Bandwidth in Hz
        f        = 915              # Frequency in MHz
        NF       = 6                # Noise Figure in dB
        Gtx      = 3                # Transmit antenna gain in dBi
        Grx      = 3                # Receive antenna gain in dBi
        
        P_noise_dBm = -174 + 10 * np.log10(B) + NF  # -174 dBm/Hz + 10log10(B) + NF ~ -117 dBm

        snr_dict = {}
        for name, data in endnodes.items():
            
            distance = distance2points(position.y, position.x, data['pos'][0], data['pos'][1])
            distance = np.sqrt( distance**2 + height**2 )

            # Free Space Path Loss (in dB)
            FSPL = (20*np.log10(f)) + (20*np.log10(distance/1000)) - (10*np.log10(1)) - (10*np.log10(1)) + 32.44

            # Attenuation due to vegetation according to UFPA model by Cardoso et al. 2025 for 24 meters height UAV
            Aveg = (0.486 * f**0.460 * distance**0.3) if distance <= 250 else 60 # UFPA Modified Exponential Decay model

            # Received Power (in dBm)
            P_rx = Ptx_dBm + Gtx + Grx - FSPL - Aveg
            
            # P_rx maximum value is Ptx_dBm + Gtx + Grx (when A2G_PL_dB = 0) = 3 + 3 + 3 = 9 dBm
            # SNR maximum value is P_rx - P_noise_dBm = 9 - (-117) = 126 dB

            if (P_rx - P_noise_dBm) < -20:
                snr_dict[name] = -21  # Minimum SNR of -21 dB
            elif (P_rx - P_noise_dBm) > 20:
                snr_dict[name] = 20  # Maximum SNR of 20 dB
            else:
                snr_dict[name] = P_rx - P_noise_dBm

        return snr_dict