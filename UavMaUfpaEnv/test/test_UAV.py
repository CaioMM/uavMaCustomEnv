import sys
import os
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from UavUfpaEnv.Utils.UAV import UAV

# Example endnodes dictionary for testing
endnodes = {
    'node1': {'max_sf': 12, 'pos': ( -1.456, -48.489 )},
    'node2': {'max_sf': 10, 'pos': ( -1.457, -48.490 )},
    'node3': {'max_sf': 9,  'pos': ( -1.458, -48.491 )},
}

def main():
    rng = np.random.default_rng(42)  # Seed for reproducibility
    try:
        uav = UAV.createUav(endnodes, np_random=rng)
        print("UAV created successfully!")
        print(uav.__print__())
    except Exception as e:
        print(f"Error creating UAV: {e}")

if __name__ == "__main__":
    main()
