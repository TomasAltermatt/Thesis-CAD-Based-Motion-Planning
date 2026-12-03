import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(project_base_dir)

import json
import pickle
import numpy as np
import redmax_py as redmax
import trimesh
from scipy.spatial.transform import Rotation

import bbox
from assets.load import load_part_ids, load_pos_quat_dict
from assets.transform import get_transform_matrix, get_transform_matrix_quat, get_pos_euler_from_transform_matrix
from planning.robot.geometry import (
    load_arm_meshes,
    load_gripper_meshes,
    load_part_meshes,
    get_arm_meshes_transforms,
    get_gripper_meshes_transforms,
    get_gripper_finger_states,
    get_gripper_base_name,
)
from planning.robot.util_arm import get_arm_chain, get_gripper_pos_quat_from_arm_q, get_gripper_path_from_arm_path
from planning.robot.sim_string import get_arm_joints
from planning.robot.workcell import get_assembly_center
from planning.run_seq_opt import SequenceOptimizer
from planning.run_seq_plan import SequencePlanner
from planning.config import OPEN_RATIO_REST
from rendering.render_motion_plan import create_assembly_dualarm_fixture_xml
from rendering.render_utils import SuppressStdout

from render_thesis_snapshot import get_all_shapes


def init_blender_scene(assembly_dir, log_dir, arm_type, gripper_type, has_ft_sensor):
    asset_dir = os.path.join(project_base_dir, 'assets')
    fixture_path = os.path.join(log_dir, 'fixture', 'fixture.obj')

    arm_meshes = load_arm_meshes(arm_type, asset_dir, visual=True, convex=False, combined=False)
    gripper_meshes = load_gripper_meshes(gripper_type, asset_dir, has_ft_sensor=True, visual=True, combined=False)
    part_meshes = load_part_meshes(assembly_dir, transform='none', combined=False)
    environment_meshes = {
        'fixture': trimesh.load_mesh(fixture_path),
        'optical_board': trimesh.load_mesh(os.path.join(asset_dir, 'optical_board.obj')),
    }

    scale = 0.1
    blender = bbox.Blender(
        width=1920,
        height=1440,
        resolution_percentage=100,
        samples=512,
        use_gpu=True,
        use_denoise=True,
        max_bounces=4,
    )

    ground_mat = bbox.mat.InvisibleMat(0.9)
    ground_shape = bbox.shape.PlaneShape(
        size=1000 * scale,
        location=(0, 0, -1 * scale),
        rotation=bbox.utils.lookat((0, 0, 0), (0, 0, 1), (1, 0, 0)),
    )
    ground_shape.set_shadow()
    ground_shape.set_mat(ground_mat)
    blender.set_shadow_threshold(0.01)
    blender.set_ambient_light(bbox.utils.Color.from_rgb(0.3, 0.3, 0.3, 1.0))

    origin = np.array([6.5, -8.0, 6.5])
    target = np.array([4.56643, -5.26702, 5.15853])
    camera = bbox.cam.PerspectiveCam(origin=origin, target=target, up=(0, 0, 1), fov=85)

    all_shapes = get_all_shapes(
        arm_type, gripper_type, has_ft_sensor,
        arm_meshes, gripper_meshes, part_meshes, environment_meshes
    )
    return blender, camera, all_shapes, arm_meshes, gripper_meshes, scale


def render_from_body_matrices(blender, camera, all_shapes, body_matrices, scale, img_file):
    for shape_name, shape_list in all_shapes.items():
        if shape_name not in body_matrices:
            continue
        mat = body_matrices[shape_name]
        R_mat = mat[:3, :3]
        t_vec = mat[:3, 3] * scale
        for shape in shape_list:
            shape.set_rotation(Rotation.from_matrix(R_mat).as_euler('xyz'))
            shape.set_location(t_vec)
            shape.set_scale(scale)
            shape.show()

    with SuppressStdout():
        blender.render(img_file, cam=camera)


def extract_keyframes_from_motion(assembly_dir, log_dir, grasps):
    """
    Replays motion.pkl in Redmax (zero rendering overhead) and extracts the exact
    sim.export_replay_matrices() dictionary at:
      - Step 0: right after base part is placed at the assembly pose
      - Steps 1..N: right at the completion of each 'assembly' insertion (before gripper opens)
    """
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
    keyframes = []  # list of (label, q_vector)
    base_placed = False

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

            # Capture Step 0: right after base part is transported to assembly pose
            if not base_placed and task == 'transport' and active_part is not None:
                keyframes.append((f'step_00_place_base_part{active_part}', q_curr.copy()))
                base_placed = True

            # Capture Steps 1..N: right at completion of each assembly insertion
            if task == 'assembly' and active_part is not None:
                step_num = len(keyframes)
                keyframes.append((f'step_{step_num:02d}_insert_part{active_part}', q_curr.copy()))

        elif body_type == 'gripper':
            finger_dof_start = dof_map[motion_type]['gripper'] + 6
            finger_dof_end = finger_dof_start + num_dof_finger
            open_ratio = path
            q_curr = q_curr.copy()
            finger_states = []
            for finger_state in get_gripper_finger_states(gripper_type, open_ratio, suffix=motion_type).values():
                finger_states.extend(finger_state)
            q_curr[finger_dof_start:finger_dof_end] = finger_states

    # Export exact body transform matrices for only our keyframes
    q_keyframes = [q for _, q in keyframes]
    sim.set_state_his(q_keyframes, [np.zeros_like(q_keyframes[0]) for _ in range(len(q_keyframes))])
    sim_matrices = sim.export_replay_matrices()
    return [(label, sim_matrices[i]) for i, (label, _) in enumerate(keyframes)]


def render_step_snapshots(assembly_dir, log_dir, out_dir, optimized=True, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'grasps.pkl'), 'rb') as fp:
        grasps = pickle.load(fp)
    arm_type, gripper_type, has_ft_sensor = grasps['arm'], grasps['gripper'], grasps['ft_sensor']

    blender, camera, all_shapes, arm_meshes, gripper_meshes, scale = init_blender_scene(
        assembly_dir, log_dir, arm_type, gripper_type, has_ft_sensor
    )

    motion_path = os.path.join(log_dir, 'motion.pkl')
    if os.path.exists(motion_path):
        print(f'[render_step_snapshots] Extracting exact keyframes from {motion_path}...')
        keyframes = extract_keyframes_from_motion(assembly_dir, log_dir, grasps)
        for idx, (label, body_matrices) in enumerate(keyframes):
            img_file = os.path.join(out_dir, f'{label}.png')
            print(f'[{idx}/{len(keyframes) - 1}] Rendering {img_file}')
            render_from_body_matrices(blender, camera, all_shapes, body_matrices, scale, img_file)
    else:
        raise FileNotFoundError(
            f'{motion_path} not found. Run planning/run_motion_plan_3.py first so exact motion states are available.'
        )


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--assembly-dir', type=str, required=True)
    parser.add_argument('--log-dir', type=str, required=True)
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--optimized', action='store_true', default=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    render_step_snapshots(args.assembly_dir, args.log_dir, args.out_dir, args.optimized, args.seed)