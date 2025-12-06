from UavMaUfpaEnv.envs.UavMaUfpaEnv import UavMaUfpaEnv
from stable_baselines3.common.env_checker import check_env

def test_env_initialization():
    env = UavMaUfpaEnv(
        num_uavs=2,
        num_endnodes=7,
        max_episode_steps=100,
        grid_size=10,
        lambda_max=5,
        debug=False,
        evaluate_mode=True,
        seed=42,
        render_mode=True
    )

    # print("Checking environment initialization...")
    # try:
    #     check_env(env, warn=True)
    #     print("Environment check passed.")
    # except Exception as e:
    #     print(f"Environment check failed: {e}")
    #     return

    print("Environment initialized successfully with the following parameters:")
    print(f"Number of UAVs: {len(env.uavs)}")
    print(f"Number of Endnodes: {len(env.endnodes)}")
    print(f"Grid Size: {env.grid_size}")
    print(f"Max Episode Steps: {env.max_episode_steps}")
    print(f"Lambda Max: {env.lambda_max}")
    assert len(env.uavs) == 2, "Incorrect number of UAVs initialized."
    assert len(env.endnodes) == 7, "Incorrect number of Endnodes initialized."
    assert env.grid_size == 10, "Grid size mismatch."
    assert env.max_episode_steps == 100, "Max episode steps mismatch."
    assert env.lambda_max == 5, "Lambda max mismatch."
    print("All checks passed.")

    print("UAVs' Initial Positions and Parameters:")
    for idx, uav in enumerate(env.uavs):
        print(f"UAV {idx} - SNR: {uav.snr}, Grid ID: {uav.grid_id}, TP: {uav.tp}, BW: {uav.bw}, SF: {uav.sf}, Associated Endnodes: {uav.associated_endnodes}")
    print("Endnodes' Initial Parameters:")
    for nameNode, data in env.endnodes.items():
        print(f"{nameNode}: Position={data['pos']}, MaxSF={data['max_sf']}, SF={data['current_sf']}, Payload={data['payload']}, TP={data['current_tp']}, BW={data['current_bw']}")

    for s in range(5):
        print("Initial energy efficiency metrics:")
        observation, info = env.reset(seed=s)
        print(f'Position after reset: {[uav.grid_id for uav in env.uavs]}')
        print("Environment reset successful. Initial observation and info obtained.")
        print("Initial Observation:", observation)
        print("Initial Info:", info)
        print(f'SNR Matrix after reset: {env.snr_matrix}')
        actions = {f'uav_{i}': env.action_space()[f'uav_{i}'].sample() for i in range(env.num_uavs)}
        observation, reward, done, truncated, info = env.step(actions)
        actionName = []
        sfs = []
        tps = []
        bws = []
        
        for uavIdx, uav in enumerate(env.uavs):
            sfs.append(uav.sf)
            tps.append(uav.tp)
            bws.append(uav.bw)
            
            # movement action is at index 0 to UAV 1, index 4 to UAV 2, etc.
            # get movement action for this UAV
            actionName.append(env.movement_actions[actions[f'uav_{uavIdx}'][0]])

            print(f'Action taken by UAV {uavIdx}: {env.movement_actions[actions[f'uav_{uavIdx}'][0]]}, SF: {uav.sf}, TP: {uav.tp}, BW: {uav.bw}')
    
        print(f'Position after step: {[uav.grid_id for uav in env.uavs]}')
        print(f'SNR Matrix after step: {env.snr_matrix}')
        print(f'Coverage after step: {info["total_coverage"]}, Energy Efficiency after step: {info["global_ee"]}')
        print(f'Step {s+1} - Action taken: {actions}, Reward: {reward}, Done: {done}, Truncated: {truncated}, Info: {info}')
        print("-" * 50)
    
if __name__ == "__main__":
    test_env_initialization()
