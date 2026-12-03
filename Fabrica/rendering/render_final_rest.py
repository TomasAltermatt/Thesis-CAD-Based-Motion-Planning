import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(project_base_dir)

import pickle
import numpy as np
import redmax_py as redmax

from assets.load import load_part_ids
from assets.transform import get_transform_matrix, get_pos_euler_from_transform_matrix
from planning.robot.geometry import get_gripper_finger_states, get_gripper_base_name
from planning.robot.util_arm import get_arm_chain, get_gripper_path_from_arm_path
from planning.robot.sim_string import get_arm_joints
from planning.config import OPEN_RATIO_REST
from rendering.render_motion_plan import create_assembly_dualarm_fixture_xml
from render_step_snapshots import init_blender_scene, render_from_body_matrices


def render_final_rest(assembly_dir, log_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(log_dir, 'grasps.pkl'), 'rb') as fp:
        grasps = pickle.load(fp)
    arm_type, gripper_type, has_ft_sensor = grasps['arm'], grasps['gripper'], grasps['ft_sensor']

    part_ids = load_part_ids(assembly_dir)
    num_parts = len(part_ids)
    fixture_dir = os.path.join(log_dir, 'fixture')
    asset_folder = os.path.join(project_base_dir, 'assets')

    with open(os.path.join(log_dir, 'motion.pkl'), 'rb') as fp:
        motion = pickle.load(fp)

    arm_chain_move = get_arm_chain(arm_type, 'move')
    arm_chain_hold = get_arm_chain(arm_type, 'hold')
    arm_chains = {'move': arm_chain_move, 'hold': arm_chain_hold}
    arm_joints = get_arm_joints(arm_type)
    num_dof_arm = len(arm_joints)

    xml_string = create_assembly_dualarm_fixture_xml(
        assembly_dir, fixture_dir, arm_chain_move, arm_chain_hold, gripper_type, has_ft_sensor
    )
    sim = redmax.Simulation(xml_string, asset_folder)

    for arm_joint_name, arm_joint_state in zip(arm_joints, arm_chain_move.rest_q):
        sim.set_joint_q_init(arm_joint_name + '_move', np.array([arm_joint_state]))
    for arm_joint_name, arm_joint_state in zip(arm_joints, arm_chain_hold.rest_q):
        sim.set_joint_q_init(arm_joint_name + '_hold', np.array([arm_joint_state]))
    finger_move_states = get_gripper_finger_states(gripper_type, OPEN_RATIO_REST, suffix='move')
    for finger_name, finger_state in finger_move_states.items():
        sim.set_joint_q_init(finger_name, np.array(finger_state))
    finger_hold_states = get_gripper_finger_states(gripper_type, OPEN_RATIO_REST, suffix='hold')
    num_dof_finger = len(finger_move_states)
    for finger_name, finger_state in finger_hold_states.items():
        sim.set_joint_q_init(finger_name, np.array(finger_state))
    sim.reset(backward_flag=False)

    dof_map = {'part': {}, 'move': {'gripper': None, 'arm': None}, 'hold': {'gripper': None, 'arm': None}}
    dof_map['part'] = {part_ids[i]: i * 6 for i in range(num_parts)}
    dof_map['move']['gripper'] = num_parts * 6
    dof_map['hold']['gripper'] = dof_map['move']['gripper'] + 6 + num_dof_finger
    dof_map['move']['arm'] = dof_map['hold']['gripper'] + 6 + num_dof_finger
    dof_map['hold']['arm'] = dof_map['move']['arm'] + num_dof_arm

    q_curr = sim.get_q()
    num_assemblies = 0

    # Step through motion.pkl to get the final rest state with all parts assembled
    for motion_step in motion:
        motion_type, body_type, path, active_part, task = motion_step[:5]

        if body_type == 'arm':
            arm_path_local = path
            arm_path = [arm_chains[motion_type].active_to_full(s) for s in arm_path_local]
            gripper_path = get_gripper_path_from_arm_path(
                arm_chains[motion_type], arm_path, gripper_type, has_ft_sensor=has_ft_sensor[motion_type]
            )
            gripper_base_name = get_gripper_base_name(gripper_type, suffix=motion_type)
            gripper_path_local = [sim.get_joint_q_from_qm(gripper_base_name, gs) for gs in gripper_path]

            arm_dof_start = dof_map[motion_type]['arm']
            arm_dof_end = arm_dof_start + num_dof_arm
            gripper_dof_start = dof_map[motion_type]['gripper']
            gripper_dof_end = gripper_dof_start + 6

            if active_part is None:
                for arm_state_local, gripper_state_local in zip(arm_path_local, gripper_path_local):
                    q_curr = q_curr.copy()
                    q_curr[arm_dof_start:arm_dof_end] = arm_state_local
                    q_curr[gripper_dof_start:gripper_dof_end] = gripper_state_local
            else:
                part_dof_start = dof_map['part'][active_part]
                part_dof_end = part_dof_start + 6
                part_state_curr = q_curr[part_dof_start:part_dof_end]
                gripper_state_curr = q_curr[gripper_dof_start:gripper_dof_end]
                gripper_to_part_transform = (
                    np.linalg.inv(get_transform_matrix(sim.get_joint_qm_from_q(gripper_base_name, gripper_state_curr)))
                    @ get_transform_matrix(sim.get_joint_qm_from_q(f'part{active_part}', part_state_curr))
                )
                for arm_state_local, gripper_state_local, gripper_state_global in zip(
                    arm_path_local, gripper_path_local, gripper_path
                ):
                    q_curr = q_curr.copy()
                    q_curr[arm_dof_start:arm_dof_end] = arm_state_local
                    q_curr[gripper_dof_start:gripper_dof_end] = gripper_state_local
                    q_curr[part_dof_start:part_dof_end] = sim.get_joint_q_from_qm(
                        f'part{active_part}',
                        get_pos_euler_from_transform_matrix(
                            get_transform_matrix(gripper_state_global) @ gripper_to_part_transform
                        ),
                    )

            if task == 'assembly' and active_part is not None:
                num_assemblies += 1

        elif body_type == 'gripper':
            finger_dof_start = dof_map[motion_type]['gripper'] + 6
            finger_dof_end = finger_dof_start + num_dof_finger
            open_ratio = path
            q_curr = q_curr.copy()
            finger_states = []
            for finger_state in get_gripper_finger_states(gripper_type, open_ratio, suffix=motion_type).values():
                finger_states.extend(finger_state)
            q_curr[finger_dof_start:finger_dof_end] = finger_states

    # Export only the final rest frame
    sim.set_state_his([q_curr], [np.zeros_like(q_curr)])
    body_matrices = sim.export_replay_matrices()[0]

    blender, camera, all_shapes, _, _, scale = init_blender_scene(
        assembly_dir, log_dir, arm_type, gripper_type, has_ft_sensor
    )

    img_file = os.path.join(out_dir, f'step_{num_assemblies + 1:02d}_final_rest.png')
    print(f'Rendering final rest pose -> {img_file}')
    render_from_body_matrices(blender, camera, all_shapes, body_matrices, scale, img_file)


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--assembly-dir', type=str, required=True)
    parser.add_argument('--log-dir', type=str, required=True)
    parser.add_argument('--out-dir', type=str, required=True)
    args = parser.parse_args()

    render_final_rest(args.assembly_dir, args.log_dir, args.out_dir)