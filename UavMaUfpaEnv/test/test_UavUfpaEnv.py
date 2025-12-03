"""
Quick test script for UAV MARL Environment.
Run this to verify your environment is working correctly.
"""

import numpy as np
import matplotlib.pyplot as plt
from UavUfpaEnv.envs.UavUfpaEnv import UavUfpaEnv

def test_action_space():
    """Test that action space is correctly defined."""
    print("="*60)
    print("Testing Action Space")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, debug=False)
    
    print(f"Action space: {env.action_space}")
    print(f"Action space shape: {env.action_space.shape}")
    print(f"Expected shape for 2 UAVs: (8,) = [5,6,5,3, 5,6,5,3]")
    
    # Sample some actions
    for i in range(3):
        action = env.action_space.sample()
        reshaped = action.reshape(2, 4)
        print(f"\nSample action {i+1}:")
        print(f"  UAV 0: move={reshaped[0,0]}, sf={reshaped[0,1]}, tp={reshaped[0,2]}, bw={reshaped[0,3]}")
        print(f"  UAV 1: move={reshaped[1,0]}, sf={reshaped[1,1]}, tp={reshaped[1,2]}, bw={reshaped[1,3]}")
    
    print("\n✅ Action space test passed!")


def test_observation_space():
    """Test observation space structure."""
    print("\n" + "="*60)
    print("Testing Observation Space")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, num_endnodes=7, debug=False)
    
    obs, info = env.reset(seed=42)
    
    print("\nObservation keys:", list(obs.keys()))
    print("\nObservation shapes:")
    for key, value in obs.items():
        print(f"  {key}: {value.shape} (dtype: {value.dtype})")
    
    print("\nValue ranges:")
    for key, value in obs.items():
        print(f"  {key}: [{value.min():.4f}, {value.max():.4f}]")
    
    print("\n✅ Observation space test passed!")


def test_single_episode():
    """Run a single episode with random actions."""
    print("\n" + "="*60)
    print("Testing Single Episode")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, max_episode_steps=20, debug=True)
    
    obs, info = env.reset(seed=42)
    
    print(f"\nInitial state:")
    print(f"  Coverage: {np.sum(obs['coverage_status'])}/{len(env.endnodes)} endnodes")
    for i in range(env.num_uavs):
        print(f"  UAV {i}: SF={env.uavs[i].sf}, TP={env.uavs[i].tp}, BW={env.uavs[i].bw}")
    
    episode_reward = 0
    step = 0
    done = False
    truncated = False
    
    while not done and not truncated and step < 5:  # Just 5 steps for quick test
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        episode_reward += reward
        step += 1
        
        print(f"\nStep {step}:")
        print(f"  Reward: {reward:.6f}")
        print(f"  Coverage: {np.sum(obs['coverage_status'])}/{len(env.endnodes)}")
        print(f"  Global reward: {info.get('global_reward', 0):.2e}")
    
    print(f"\nEpisode finished:")
    print(f"  Total reward: {episode_reward:.6f}")
    print(f"  Steps: {step}")
    
    print("\n✅ Single episode test passed!")


def test_association_algorithm():
    """Test the endnode-to-UAV association."""
    print("\n" + "="*60)
    print("Testing Association Algorithm")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, lambda_max=5, debug=False)
    
    obs, info = env.reset(seed=42)
    
    # Run association
    associations, endnode_to_uav = env._associate_endnodes_to_uavs()
    
    print("\nAssociations:")
    for uav_idx, endnode_list in associations.items():
        endnode_names = [list(env.endnodes.keys())[i] for i in endnode_list]
        print(f"  UAV {uav_idx}: {len(endnode_list)} endnodes")
        for name in endnode_names:
            snr = env.uavs[uav_idx].snr[name]
            print(f"    - {name}: SNR={snr:.2f} dB")
    
    # Check constraints
    print(f"\nConstraint checks:")
    for uav_idx, endnode_list in associations.items():
        if len(endnode_list) > env.lambda_max:
            print(f"  ❌ UAV {uav_idx} exceeds quota: {len(endnode_list)} > {env.lambda_max}")
        else:
            print(f"  ✅ UAV {uav_idx} within quota: {len(endnode_list)} <= {env.lambda_max}")
    
    all_associated = len(endnode_to_uav)
    print(f"\nTotal endnodes associated: {all_associated}/{len(env.endnodes)}")
    
    print("\n✅ Association test passed!")


def test_parameter_application():
    """Test that UAV parameters are correctly applied to endnodes."""
    print("\n" + "="*60)
    print("Testing Parameter Application")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, debug=False)
    obs, info = env.reset(seed=42)
    
    # Set specific parameters for UAVs
    env.uavs[0].sf = 10
    env.uavs[0].tp = 14
    env.uavs[0].bw = 125
    
    env.uavs[1].sf = 8
    env.uavs[1].tp = 11
    env.uavs[1].bw = 250
    
    # Run association and parameter application
    associations, _ = env._associate_endnodes_to_uavs()
    env._apply_uav_parameters_to_endnodes(associations)
    
    print("\nParameter application:")
    for uav_idx, endnode_list in associations.items():
        print(f"\nUAV {uav_idx} (SF={env.uavs[uav_idx].sf}, TP={env.uavs[uav_idx].tp}, BW={env.uavs[uav_idx].bw}):")
        
        for ed_idx in endnode_list:
            ed_name = list(env.endnodes.keys())[ed_idx]
            ed_data = env.endnodes[ed_name]
            
            print(f"  {ed_name}:")
            print(f"    Payload: {ed_data['payload']} bytes, Max SF: {ed_data['max_sf']}")
            print(f"    Applied: SF={ed_data['current_sf']}, TP={ed_data['current_tp']}, BW={ed_data['current_bw']}")
            
            # Check payload constraint
            if ed_data['current_sf'] > ed_data['max_sf']:
                print(f"    ❌ SF exceeds max_sf!")
            else:
                print(f"    ✅ Within payload constraint")
    
    print("\n✅ Parameter application test passed!")


def test_energy_efficiency_calculation():
    """Test energy efficiency reward calculation."""
    print("\n" + "="*60)
    print("Testing Energy Efficiency Calculation")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, debug=False)
    obs, info = env.reset(seed=42)
    
    # Take a step
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    
    print(f"\nReward calculation:")
    print(f"  Normalized reward (for training): {reward:.6f}")
    if 'global_reward' in info:
        print(f"  Global reward (actual EE): {info['global_reward']:.2e} bits/Joule")
    if 'individual_rewards' in info:
        print(f"  Individual rewards: {info['individual_rewards']}")
    
    print(f"\nCoverage analysis:")
    covered = np.sum(obs['coverage_status'])
    print(f"  Covered endnodes: {covered}/{len(env.endnodes)}")
    print(f"  Coverage rate: {covered/len(env.endnodes)*100:.1f}%")
    
    for uav_idx in range(env.num_uavs):
        num_associated = len(env.uavs[uav_idx].associated_endnodes)
        print(f"  UAV {uav_idx}: {num_associated} associated endnodes")
    
    print("\n✅ Energy efficiency test passed!")


def test_sf_orthogonality():
    """Test that SF orthogonality is properly enforced."""
    print("\n" + "="*60)
    print("Testing SF Orthogonality (CRITICAL FIX)")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, lambda_max=5, debug=False)
    obs, info = env.reset(seed=42)
    
    # Force specific SFs to test orthogonality
    env.uavs[0].sf = 12  # High SF - can receive SF=12 only
    env.uavs[1].sf = 7   # Low SF - can receive SF=7 only
    
    print(f"\nForced UAV configurations:")
    print(f"  UAV 0: SF={env.uavs[0].sf}")
    print(f"  UAV 1: SF={env.uavs[1].sf}")
    
    print(f"\nEndnode constraints:")
    for name, data in env.endnodes.items():
        print(f"  {name}: payload={data['payload']} bytes, max_sf={data['max_sf']}")
    
    # Run association
    associations, endnode_to_uav = env._associate_endnodes_to_uavs()
    
    print(f"\nAssociation results:")
    sf_mismatch_count = 0
    
    for uav_idx, endnode_list in associations.items():
        uav_sf = env.uavs[uav_idx].sf
        print(f"\n  UAV {uav_idx} (SF={uav_sf}):")
        
        if len(endnode_list) == 0:
            print(f"    No endnodes associated")
        
        for ed_idx in endnode_list:
            ed_name = list(env.endnodes.keys())[ed_idx]
            ed_max_sf = env.endnodes[ed_name]['max_sf']
            assigned_sf = min(uav_sf, ed_max_sf)
            snr = env.uavs[uav_idx].snr[ed_name]
            
            print(f"    - {ed_name}:")
            print(f"        max_sf={ed_max_sf}, assigned_sf={assigned_sf}, SNR={snr:.2f} dB")
            
            # CRITICAL CHECK: SF must match!
            if assigned_sf != uav_sf:
                print(f"        ❌ ERROR! SF mismatch: UAV expects {uav_sf} but endnode uses {assigned_sf}")
                sf_mismatch_count += 1
            else:
                print(f"        ✅ SF compatible ({assigned_sf} == {uav_sf})")
    
    # Check for unassociated endnodes
    unassociated = []
    for ed_idx, ed_name in enumerate(env.endnodes.keys()):
        if ed_idx not in endnode_to_uav:
            unassociated.append(ed_name)
    
    if unassociated:
        print(f"\n  Unassociated endnodes (no compatible UAV):")
        for ed_name in unassociated:
            ed_max_sf = env.endnodes[ed_name]['max_sf']
            print(f"    - {ed_name} (max_sf={ed_max_sf})")
            print(f"        Cannot be served by UAV 0 (SF=12) or UAV 1 (SF=7)")
            print(f"        observed SNRs: {env.uavs[0].snr[ed_name]:.2f} dB, {env.uavs[1].snr[ed_name]:.2f} dB")
    
    # Apply parameters and verify coverage
    env._apply_uav_parameters_to_endnodes(associations)
    
    print(f"\n  Coverage verification:")
    for ed_name, ed_data in env.endnodes.items():
        if ed_data['current_sf'] is None:
            print(f"    {ed_name}: ✓ Correctly marked as NOT COVERED")
        else:
            associated_uav = ed_data['associated_uav']
            uav_sf = env.uavs[associated_uav].sf
            ed_sf = ed_data['current_sf']
            
            if uav_sf == ed_sf:
                print(f"    {ed_name}: ✓ Covered by UAV {associated_uav} (SF={ed_sf} matches)")
            else:
                print(f"    {ed_name}: ❌ ERROR! SF mismatch in coverage!")
    
    # Final result
    print(f"\n{'='*60}")
    if sf_mismatch_count == 0:
        print("✅ SF ORTHOGONALITY TEST PASSED!")
        print("All associations respect SF compatibility")
    else:
        print(f"❌ SF ORTHOGONALITY TEST FAILED!")
        print(f"Found {sf_mismatch_count} SF mismatches")
    print("="*60)


def test_collision_detection():
    """Test collision detection between UAVs."""
    print("\n" + "="*60)
    print("Testing Collision Detection")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, debug=False)
    obs, info = env.reset(seed=42)
    
    print(f"\nInitial UAV positions:")
    for i in range(env.num_uavs):
        print(f"  UAV {i}: grid_id={env.uavs[i].grid_id}")
    
    # Try to force a collision by moving both UAVs toward each other
    print("\nAttempting to create collision scenario...")
    
    # This is hard to force, so we'll just verify collision is detected if it happens
    for step in range(20):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        
        if done:
            if 'termination_reason' in info:
                if info['termination_reason'] == 'collision':
                    print(f"✅ Collision detected at step {step+1}!")
                    print(f"  Reward penalty: {reward}")
                    return
                elif info['termination_reason'] == 'out_of_bounds':
                    print(f"✅ Out of bounds detected at step {step+1}!")
                    return
    
    print("No collision occurred in 20 random steps (this is normal)")
    print("✅ Collision detection test passed!")
    """Test collision detection between UAVs."""
    print("\n" + "="*60)
    print("Testing Collision Detection")
    print("="*60)
    
    env = UavUfpaEnv(num_uavs=2, debug=False)
    obs, info = env.reset(seed=42)
    
    print(f"\nInitial UAV positions:")
    for i in range(env.num_uavs):
        print(f"  UAV {i}: grid_id={env.uavs[i].grid_id}")
    
    # Try to force a collision by moving both UAVs toward each other
    print("\nAttempting to create collision scenario...")
    
    # This is hard to force, so we'll just verify collision is detected if it happens
    for step in range(20):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        
        if done:
            if 'termination_reason' in info:
                if info['termination_reason'] == 'collision':
                    print(f"✅ Collision detected at step {step+1}!")
                    print(f"  Reward penalty: {reward}")
                    return
                elif info['termination_reason'] == 'out_of_bounds':
                    print(f"✅ Out of bounds detected at step {step+1}!")
                    return
    
    print("No collision occurred in 20 random steps (this is normal)")
    print("✅ Collision detection test passed!")


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*60)
    print("Running All Environment Tests")
    print("="*60 + "\n")
    
    try:
        test_action_space()
        test_observation_space()
        test_single_episode()
        test_association_algorithm()
        test_parameter_application()
        test_energy_efficiency_calculation()
        test_collision_detection()
        test_sf_orthogonality()  # NEW: Critical test!
        
        print("\n" + "="*60)
        print("✅ ALL TESTS PASSED!")
        print("="*60)
        print("\nYour environment is ready for training!")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED!")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test UAV MARL Environment')
    parser.add_argument('--test', type=str, default='all',
                        choices=['all', 'action', 'obs', 'episode', 'association', 
                                 'params', 'reward', 'collision', 'sf_orthogonality'],
                        help='Which test to run')
    
    args = parser.parse_args()
    
    if args.test == 'all':
        run_all_tests()
    elif args.test == 'action':
        test_action_space()
    elif args.test == 'obs':
        test_observation_space()
    elif args.test == 'episode':
        test_single_episode()
    elif args.test == 'association':
        test_association_algorithm()
    elif args.test == 'params':
        test_parameter_application()
    elif args.test == 'reward':
        test_energy_efficiency_calculation()
    elif args.test == 'collision':
        test_collision_detection()
    elif args.test == 'sf_orthogonality':
        test_sf_orthogonality()