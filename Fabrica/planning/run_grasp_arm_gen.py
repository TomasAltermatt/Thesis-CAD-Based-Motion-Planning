import os
os.environ['OMP_NUM_THREADS'] = '1'
import sys


project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, project_base_dir)

# ADD THIS: This points one level higher to 'THESIS-CAD-BASED...', where 'matrix_code' lives
workspace_dir = os.path.abspath(os.path.join(project_base_dir, '..'))
sys.path.insert(0, workspace_dir)

import numpy as np
import os
from argparse import ArgumentParser
from tqdm import tqdm
import trimesh
from time import time
from scipy.spatial.transform import Rotation as R
import pickle
import json
from json_load_append import update_json_stats
from assets.transform import get_transform_from_path
from planning.robot.util_grasp import compute_antipodal_pairs, generate_gripper_states, get_antipodal_aligned_grasp, sample_points_with_normal_alignment, get_grasp_info_from_gripper_state, get_reverse_grasp
from planning.robot.util_arm import get_arm_chain, get_ik_target_orientation, get_gripper_pos_quat_from_arm_q, get_ft_pos_from_gripper_pos_quat
from planning.robot.workcell import get_dual_arm_box
from planning.robot.workcell import get_fixture_min_y, get_max_bin_size_blocking
from planning.robot.geometry import load_arm_meshes, transform_gripper_meshes, transform_arm_meshes, get_arm_meshes_transforms, get_gripper_meshes_transforms, get_buffered_arm_meshes, \
    get_gripper_base_name, get_gripper_open_ratio, get_gripper_finger_names, get_gripper_knuckle_names
from planning.config import RETRACT_OPEN_RATIO, CHECK_GRIPPERS_INTERLOCK
from planning.run_grasp_gen import GraspGenerator, Grasp
from utils.parallel import parallel_execute
from matrix_code.IM_Generation.functions import evaluate_optimized_action


class GraspArmGenerator(GraspGenerator):

    def __init__(self, asset_folder, assembly_dir, preced_graph, gripper_type=None, arm_type=None, has_ft_sensor=None, seed=0, n_surface_pt=100, n_angle=10, antipodal_thres=0.95, ik_optimizer=None, ik_regularization=None, offset_delta=0.0, reduced_limit=0.0, use_cython=True):
        GraspGenerator.__init__(self, asset_folder, assembly_dir, preced_graph, gripper_type=gripper_type, arm_type=arm_type, has_ft_sensor=has_ft_sensor['move'] or has_ft_sensor['hold'], seed=seed, n_surface_pt=n_surface_pt, n_angle=n_angle, antipodal_thres=antipodal_thres, offset_delta=offset_delta)
        self.use_cython = use_cython
        # New attribute to save part things
        self.part_extraction_tunnels = {}
        for part_id in self.part_ids:
            path = self.G_preced.nodes[part_id]['path']
            if path is not None:
                # --- 1. CHECK THE ENTIRE PATH ---
                # Densely sample the path (e.g., 50 points) to capture its true continuous geometry
                full_path_transforms = get_transform_from_path(path, n_sample=50)
                
                positions = [t[:3, 3] for t in full_path_transforms]
                total_dist = sum(np.linalg.norm(positions[i+1] - positions[i]) for i in range(len(positions)-1))
                direct_dist = np.linalg.norm(positions[-1] - positions[0])
                
                # --- 2. THE STRICT GATE ---
                # If the FULL continuous path length matches the direct distance, it's truly straight
                if abs(total_dist - direct_dist) < 1e-3:
                    
                    # 3. ONLY THEN do we build the 3-timestep tunnel for the FCL loop bypass
                    part_transforms = get_transform_from_path(path, n_sample=3)
                    raw_bounds = self.part_meshes[part_id].bounds
                    bounds_hom = np.hstack((raw_bounds, np.ones((2, 1))))

                    start_bounds = (part_transforms[1] @ bounds_hom.T).T[:, :3]
                    end_bounds = (part_transforms[-1] @ bounds_hom.T).T[:, :3]
                    
                    # Cache the master tunnel boundaries ONCE
                    self.part_extraction_tunnels[part_id] = {
                        'min': np.minimum(np.min(start_bounds, axis=0), np.min(end_bounds, axis=0)),
                        'max': np.maximum(np.max(start_bounds, axis=0), np.max(end_bounds, axis=0))
                    }
        
        # arm
        self.arm_type = arm_type
        self.arm_meshes = load_arm_meshes(arm_type, asset_folder)
        self.arm_meshes_buffered = get_buffered_arm_meshes(self.arm_meshes) # this adds clearance to arm mesh to avoid collisions
        self.arm_col_manager_buffered = trimesh.collision.CollisionManager()
        for name, mesh in self.arm_meshes_buffered.items():
            self.arm_col_manager_buffered.add_object(name, mesh)
        self.ik_optimizer = ik_optimizer
        self.ik_regularization = ik_regularization
        self.has_ft_sensor = has_ft_sensor

        # THIS ENTIRE BLOCK IS TO CHECK COLLISIONS OF THE MOVE AND HOLD GRASPS INCLUDING THE ARM AND GRIPPER
        # BUFFER IS TO GIVE SOME SAFETY MARGIN DUE TO SLIGHT DIFFERENCES WITH REALITY AND SIMULATION
        self.col_manager_move_buffered, self.col_manager_hold_buffered = trimesh.collision.CollisionManager(), trimesh.collision.CollisionManager()
        self.col_manager_hold = trimesh.collision.CollisionManager()  # unbuffered hold manager
        for name, mesh in self.gripper_meshes_buffered.items(): # gripper meshes_buffered is initialized in GraspGenerator
            self.col_manager_move_buffered.add_object(name, mesh)
            self.col_manager_move_buffered.add_object(name + '_open', mesh) # gripper fingers opened
            self.col_manager_hold_buffered.add_object(name, mesh)
            self.col_manager_hold_buffered.add_object(name + '_open', mesh) # gripper fingers opened
        for name, mesh in self.gripper_meshes.items():  # unbuffered gripper meshes for hold
            self.col_manager_hold.add_object(name, mesh)
            self.col_manager_hold.add_object(name + '_open', mesh)
        for name, mesh in self.arm_meshes_buffered.items():
            self.col_manager_move_buffered.add_object(name, mesh)
            self.col_manager_hold_buffered.add_object(name, mesh)
        for name, mesh in self.arm_meshes.items():  # unbuffered arm meshes for hold
            self.col_manager_hold.add_object(name, mesh)

        #self.arm_chains = {'move': get_arm_chain(arm_type, 'move', reduced_limit=reduced_limit), 'hold': get_arm_chain(arm_type, 'hold', reduced_limit=reduced_limit)}
        # Universalize arm chains to allow hold-move for both arms (expected to slow down but more versatile)
        self.arm_chains = {
            'move_right': get_arm_chain(arm_type, 'move', reduced_limit=reduced_limit, side='right'),
            'move_left': get_arm_chain(arm_type, 'move', reduced_limit=reduced_limit, side='left'),
            'hold_right': get_arm_chain(arm_type, 'hold', reduced_limit=reduced_limit, side='right'),
            'hold_left': get_arm_chain(arm_type, 'hold', reduced_limit=reduced_limit, side='left')
        }


        # gripper knuckle
        self.gripper_knuckle_names = get_gripper_knuckle_names(self.gripper_type)
        self.gripper_knuckle_meshes = {name: self.gripper_meshes[name] for name in self.gripper_knuckle_names}

        # safety box
        self.box_col_manager = {}
        for motion_type, (box_lower, box_upper) in zip(['move', 'hold'], get_dual_arm_box(arm_type)):
            self.box_col_manager[motion_type] = trimesh.collision.CollisionManager()
            box_inner_mesh = trimesh.creation.box(bounds=np.vstack([box_lower - 0.1, box_upper]))
            box_outer_mesh = trimesh.creation.box(bounds=np.vstack([box_lower - 1.0, box_upper + 1.0]))
            box_mesh = box_outer_mesh.difference(box_inner_mesh)
            self.box_col_manager[motion_type].add_object('box', box_mesh)

        self.box_col_manager['right'] = self.box_col_manager['move']
        self.box_col_manager['left'] = self.box_col_manager['hold']

        # --- NEW: CACHE TRANSFORMED STATIC MESHES ONCE ---
        self.static_part_meshes_cache = {}
        for pid in self.part_ids:
            mesh = self.part_meshes[pid].copy()
            mesh.apply_transform(self.part_final_transforms[pid])
            _ = mesh.face_adjacency # Pre-build the adjacency graph for Cython here!
            self.static_part_meshes_cache[pid] = mesh

        # --- NEW: CACHE GRIPPER CYTHON PROXY (MAX OPEN) ---
        # Build a single "Fat" Convex Hull of the fully open gripper at the origin ONCE.
        open_transforms = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes_buffered, np.zeros(3), np.array([0, 0, 0, 1]), np.eye(4), 1.0)
        all_verts = []
        for name, transform in open_transforms.items():
            verts = self.gripper_meshes_buffered[name].vertices
            verts_hom = np.hstack((verts, np.ones((len(verts), 1))))
            all_verts.append((transform @ verts_hom.T).T[:, :3])
        
        base_proxy = trimesh.PointCloud(np.vstack(all_verts)).convex_hull
        self.gripper_proxy_faces = base_proxy.faces
        self.gripper_proxy_face_adj = base_proxy.face_adjacency
        self.gripper_proxy_verts = base_proxy.vertices
        self.gripper_proxy_verts_hom = np.hstack((self.gripper_proxy_verts, np.ones((len(self.gripper_proxy_verts), 1))))
        # -------------------------------------------------

        # --- FIX: REBUILD INHERITED FIXTURE BOX ---
        if 'fixture' in self.ground_col_manager._objs:
            self.ground_col_manager.remove_object('fixture')
            
        correct_bin_size = get_max_bin_size_blocking(self.arm_type)
        self.fixture_box = trimesh.creation.box(
            (correct_bin_size[0], correct_bin_size[1], 100.0), 
            transform=trimesh.transformations.translation_matrix([0, correct_bin_size[1] / 2 + get_fixture_min_y(self.arm_type), 50.0])
        )
        self.ground_col_manager.add_object('fixture', self.fixture_box)
        # ------------------------------------------

    def visualize_col_managers(self, col_managers, other_meshes=[]):
        meshes = {}
        meshes.update(self.arm_meshes_buffered)
        meshes.update(self.gripper_meshes_buffered)
        meshes.update({name + '_open': mesh for name, mesh in self.gripper_meshes_buffered.items()})
        meshes.update(self.part_meshes)
        meshes_viz = []
        for col_manager in col_managers:
            transforms = {}
            for name in col_manager._objs:
                o = col_manager._objs[name]["obj"]
                transform_fcl = o.getTransform()
                transforms[name] = np.eye(4)
                transforms[name][:3, 3] = transform_fcl.getTranslation()
                transforms[name][:3, :3] = transform_fcl.getRotation()
            meshes_viz_i = {name: meshes[name].copy().apply_transform(transforms[name]) for name in transforms}
            meshes_viz.extend(list(meshes_viz_i.values()))
        trimesh.Scene(meshes_viz + list(other_meshes)).show()

    # I check feasibility of a grasp on a SINGLE part, both in hold and move, so this is feasibility check saves the grasps on both 
    # move and hold
    def check_grasp_feasible(self, grasp, part_id, verbose=False):
        stats = [0, 0] # [fcl_skips, fcl_calls]
        result = self._check_grasp_feasible_inner(grasp, part_id, stats, verbose)
        return result, stats
    
    def _check_grasp_feasible_inner(self, grasp, part_id, stats, verbose=False):
        # Compute before checking feasibility since this is done anyways in new_generate_grasps
        if grasp.contact_points is None:
            grasp = self.compute_contact_points(grasp, part_id, self.n_surface_pt)
            if len(grasp.contact_points) == 0:
                return None

        verbose = 0
        
        n_timestep = 3
        parts_after = self.G_preced.nodes[part_id]['parts_after']

        path = self.G_preced.nodes[part_id]['path']
        if path is not None:
            part_transforms = get_transform_from_path(path, n_sample=n_timestep) # transforms euler coords to 4x4 matrix
        else:
            part_transforms = [self.part_final_transforms[part_id]]


        # grasp = get_antipodal_aligned_grasp(self.gripper_type, grasp) # NOTE: seems unstable for control

        # we return this to store the feasible grasps for move and hold
        #grasps = {'move': [grasp.copy() for _ in range(len(part_transforms))], 'hold': grasp.copy()}
        grasps = {key: [grasp.copy() for _ in range(len(part_transforms))] if 'move' in key else grasp.copy() for key in self.arm_chains.keys()}

        parts_in_collision_move = {k: set() for k in self.arm_chains if 'move' in k}
        parts_in_collision_hold = {k: {'move': set(), 'fix': set()} for k in self.arm_chains if 'hold' in k}

        def kill_move_grasps():
            for k in grasps:
                if 'move' in k: grasps[k] = None

        def all_move_dead():
            return all(grasps[k] is None for k in grasps if 'move' in k)

        '''
        Check move grasps - fix parts and hold grasp - fix parts collision
        '''
        try:
            for timestep, part_transform in enumerate(part_transforms):
                part_rel_transform = part_transform @ np.linalg.inv(part_transforms[0])
                grasp_t = self.transform_grasp(grasp, part_rel_transform) 
                for k in grasps:
                    if 'move' in k and grasps[k] is not None:
                        grasps[k][timestep] = grasp_t.copy()
                gripper_pos, gripper_quat, grasp_open_ratio = grasp_t.pos, grasp_t.quat, grasp_t.open_ratio
                ft_pos = get_ft_pos_from_gripper_pos_quat(self.gripper_type, gripper_pos, gripper_quat)

                if timestep == 0: 
                    retract_open_ratio = min(grasp_open_ratio + RETRACT_OPEN_RATIO, 1.0)
                    open_ratios = [grasp_open_ratio, retract_open_ratio]
                else:
                    open_ratios = [grasp_open_ratio]


                current_transforms = self.part_final_transforms.copy()
                current_transforms[part_id] = part_transform
                self.apply_transforms_to_col_manager(self.part_col_manager, current_transforms)


                action_vec = self.G_preced.nodes[part_id].get('action', None)
                is_straight_path = self.G_preced.nodes[part_id].get('is_straight', False)
                #print(is_straight_path)

                # THIS CHECK IS FOR ONLY THE FLOATING GRIPPER NOT CONSIDERING THE ARM YET
                for open_ratio in open_ratios:

                    # gripper collision manager
                    gripper_transforms = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos, gripper_quat, np.eye(4), min(open_ratio + 0.05, 1.0)) 

                    skip_other_parts_fcl = False
                    # COMMENT THE BLOCK OUT WHEN NOT USING CYTHON FOR TIME TESTS
                    # --- NEW: ZERO-OVERHEAD CYTHON GATEKEEPER ---
                    if self.use_cython and is_straight_path and action_vec is not None and timestep == 0:
                        
                        # 1. Pure NumPy Transform of the Pre-Cached Proxy
                        base_transform = np.eye(4)
                        base_transform[:3, 3] = gripper_pos
                        base_transform[:3, :3] = R.from_quat(gripper_quat).as_matrix()
                        
                        new_verts = (base_transform @ self.gripper_proxy_verts_hom.T).T[:, :3]
                        
                        # 2. Inject into Trimesh (process=False prevents heavy recalculations)
                        mock_gripper_convex = trimesh.Trimesh(vertices=new_verts, faces=self.gripper_proxy_faces, process=False)
                        # Forcibly inject the pre-computed face adjacency graph
                        mock_gripper_convex._cache['face_adjacency'] = self.gripper_proxy_face_adj
                        
                        # 3. Sweep the Proxy through Cython
                        cython_collision = False
                        for part_id_i in self.part_ids:
                            if part_id_i == part_id: continue
                            
                            part_b_mesh = self.static_part_meshes_cache[part_id_i]
                            
                            pos_entry, _ = evaluate_optimized_action(
                                part_a_mesh=mock_gripper_convex, 
                                part_b_mesh=part_b_mesh, 
                                raw_opt_action=action_vec
                            )
                            if pos_entry > 0:
                                cython_collision = True
                                break
                        
                        # 4. The Gate: If clear, bypass FCL for other parts!
                        if not cython_collision:
                            skip_other_parts_fcl = True
                            stats[0] += 1 # Record fcl skip
                        else:
                            stats[1] += 1 # Record fcl call
                    else:
                        stats[1] += 1 # Record fcl call
                    # -------------------------------------------
                    
                    
                    

                    self.apply_transforms_to_col_manager(self.gripper_col_manager, gripper_transforms)
                    self.apply_transforms_to_col_manager(self.gripper_col_manager_buffered, gripper_transforms)

                    # check gripper-ground collision
                    if self.gripper_col_manager_buffered.in_collision_other(self.ground_col_manager):
                        if verbose: print('[check_grasp_feasible] gripper-ground collision')
                        if timestep == 0: return None
                        else: kill_move_grasps(); break
                    
                    # check gripper-part collision (ALWAYS check the part we are holding)
                    _, contact_data = self.gripper_col_manager.in_collision_other(self.part_col_manager, return_data=True)
                    for cdata in contact_data:
                        if part_id in cdata.names:
                            if timestep == 0: return None
                            else: kill_move_grasps(); break
                    if all_move_dead(): break

                    # Only run the heavy FCL broadphase and knuckle checks if Cython flagged a potential hit
                    if not skip_other_parts_fcl:
                        _, contact_data = self.gripper_col_manager_buffered.in_collision_other(self.part_col_manager, return_data=True)
                        for cdata in contact_data:
                            for part_id_i in self.part_ids:
                                if part_id_i == part_id: continue
                                if part_id_i in cdata.names:
                                    if part_id_i in parts_after:
                                        if verbose: print('[check_grasp_feasible] gripper-after parts collision')
                                        if timestep == 0: return None
                                        else: kill_move_grasps(); break
                                    for k in parts_in_collision_move: parts_in_collision_move[k].add(part_id_i) 
                                    if timestep == 0:
                                        for k in parts_in_collision_hold:
                                            parts_in_collision_hold[k]['fix'].add(part_id_i)
                                            parts_in_collision_hold[k]['move'].add(part_id_i)
                        if all_move_dead(): break

                        
                        
                        # FIX: Moved the knuckle check INSIDE the fallback!
                        if timestep == 0 and open_ratio == open_ratios[0] and len(self.gripper_knuckle_names) > 0:
                            gripper_knuckle_meshes = {name: mesh.copy().apply_transform(gripper_transforms[name]) for name, mesh in self.gripper_knuckle_meshes.items()}
                            knuckle_mesh = trimesh.util.concatenate(list(gripper_knuckle_meshes.values())).convex_hull
                            _, contact_data = self.part_col_manager.in_collision_single(knuckle_mesh, return_data=True)
                            for cdata in contact_data:
                                for part_id_i in self.part_ids:
                                    if part_id_i == part_id: continue
                                    if part_id_i in cdata.names:
                                        if part_id_i in parts_after:
                                            if verbose: print('[check_grasp_feasible] gripper-knuckle-after parts collision')
                                            return None
                                        for k in parts_in_collision_move: parts_in_collision_move[k].add(part_id_i)
                                        for k in parts_in_collision_hold:
                                            parts_in_collision_hold[k]['fix'].add(part_id_i)
                                            parts_in_collision_hold[k]['move'].add(part_id_i)

                        
                    # ------------------------------------
                    # _, contact_data = self.gripper_col_manager_buffered.in_collision_other(self.part_col_manager, return_data=True)
                    # for cdata in contact_data:
                    #     for part_id_i in self.part_ids:
                    #         if part_id_i == part_id: continue
                    #         if part_id_i in cdata.names:
                    #             if part_id_i in parts_after: 
                    #                 if verbose: print('[check_grasp_feasible] gripper-after parts collision')
                    #                 if timestep == 0: return None
                    #                 else: grasps['move'] = None; break
                    #             parts_in_collision_move.add(part_id_i) 
                    #             if timestep == 0:
                    #                 parts_in_collision_hold['fix'].add(part_id_i)
                    #                 parts_in_collision_hold['move'].add(part_id_i)
                    #     if grasps['move'] is None: break
                    # if grasps['move'] is None: break
                    
                    # # check gripper knuckle-part collision 
                    # if timestep == 0 and open_ratio == open_ratios[0] and len(self.gripper_knuckle_names) > 0:
                    #     gripper_knuckle_meshes = {name: mesh.copy().apply_transform(gripper_transforms[name]) for name, mesh in self.gripper_knuckle_meshes.items()}
                    #     knuckle_mesh = trimesh.util.concatenate(list(gripper_knuckle_meshes.values())).convex_hull
                    #     _, contact_data = self.part_col_manager.in_collision_single(knuckle_mesh, return_data=True)
                    #     for cdata in contact_data:
                    #         for part_id_i in self.part_ids:
                    #             if part_id_i == part_id: continue
                    #             if part_id_i in cdata.names:
                    #                 if part_id_i in parts_after:
                    #                     if verbose: print('[check_grasp_feasible] gripper-knuckle-after parts collision')
                    #                     return None
                    #                 parts_in_collision_move.add(part_id_i)
                    #                 parts_in_collision_hold['fix'].add(part_id_i)
                    #                 parts_in_collision_hold['move'].add(part_id_i)


                # HERE WE START CHECKING THE ARM IK AND COLLISIONS
                # HERE WE START CHECKING THE ARM IK AND COLLISIONS
                for arm_key, arm_chain in self.arm_chains.items():
                    motion_type = arm_key.split('_')[0]
                    physical_side = arm_key.split('_')[1] if '_' in arm_key else motion_type
                    if timestep > 0 and (motion_type == 'hold' or grasps[arm_key] is None): continue

                    # Map hardware properties to the physical side, not the task
                    hardware_ft_key = 'move' if physical_side == 'right' else 'hold'
                    target_pos = ft_pos if self.has_ft_sensor[hardware_ft_key] else gripper_pos


                    # check IK
                    gripper_ori = get_ik_target_orientation(arm_chain, self.gripper_type, gripper_quat)
                    if timestep == 0:
                        arm_q_default = arm_chain.active_to_full(arm_chain.rest_q)
                        optimizer = self.ik_optimizer
                        regularization_parameter = self.ik_regularization
                    else:
                        arm_q_default = grasps[arm_key][timestep - 1].arm_q
                        optimizer = 'L-BFGS-B'
                        regularization_parameter = 0.0
                    arm_q, ik_success = arm_chain.inverse_kinematics_above_ground(target_position=target_pos, target_orientation=gripper_ori, orientation_mode='all', initial_position=arm_q_default, optimizer=optimizer, regularization_parameter=regularization_parameter)
                    if not ik_success:
                        if verbose: print(f'[check_grasp_feasible] IK failed for {arm_key} (inverse kinematics unsuccessful)')
                        grasps[arm_key] = None
                        continue
                    debug_gripper_pos, debug_gripper_quat = get_gripper_pos_quat_from_arm_q(arm_chain, arm_q, self.gripper_type, has_ft_sensor=self.has_ft_sensor[hardware_ft_key])
                    pos_match = np.allclose(gripper_pos, debug_gripper_pos, atol=1e-4)
                    quat_match = np.allclose(gripper_quat, debug_gripper_quat, atol=1e-4) or np.allclose(gripper_quat, -debug_gripper_quat, atol=1e-4)
                    if not (pos_match and quat_match):
                        if verbose: print(f'[check_grasp_feasible] IK failed for {arm_key} (debug gripper pose mismatch)')
                        grasps[arm_key] = None
                        continue
                
                    # arm collision manager
                    arm_transforms = get_arm_meshes_transforms(self.arm_meshes_buffered, arm_chain, arm_q)
                    self.apply_transforms_to_col_manager(self.arm_col_manager_buffered, arm_transforms)
                    box_key = arm_key.split('_')[1] if '_' in arm_key else motion_type

                    # check arm-ground/box collision
                    _, objs_in_collision_ground = self.arm_col_manager_buffered.in_collision_other(self.ground_col_manager, return_names=True)
                    _, objs_in_collision_box = self.arm_col_manager_buffered.in_collision_other(self.box_col_manager[box_key], return_names=True)
                    objs_in_collision = list(objs_in_collision_ground) + list(objs_in_collision_box)
                    for obj_pair in objs_in_collision:
                        if arm_chain.get_base_link_name() in obj_pair: continue
                        if verbose: print(f'[check_grasp_feasible] arm-ground collision: {obj_pair}')
                        grasps[arm_key] = None
                        break
                    if grasps[arm_key] is None: continue

                    # check arm-part collision
                    _, objs_in_collision = self.arm_col_manager_buffered.in_collision_other(self.part_col_manager, return_names=True)
                    for obj_pair in objs_in_collision:
                        if part_id in obj_pair:
                            if verbose: print(f'[check_grasp_feasible] arm-grasping part collision: {obj_pair}')
                            grasps[arm_key] = None
                            break
                        for part_id_i in self.part_ids:
                            if part_id_i in obj_pair:
                                if part_id_i in parts_after:
                                    if verbose: print('[check_grasp_feasible] arm-after parts collision')
                                    grasps[arm_key] = None
                                    break
                                if motion_type == 'move':
                                    parts_in_collision_move[arm_key].add(part_id_i)
                                elif motion_type == 'hold':
                                    parts_in_collision_hold[arm_key]['fix'].add(part_id_i)
                                    parts_in_collision_hold[arm_key]['move'].add(part_id_i)
                        if grasps[arm_key] is None: break
                    if grasps[arm_key] is None: continue
                
                    # check arm self-collision
                    _, collision_names = self.arm_col_manager_buffered.in_collision_internal(return_names=True)
                    for (col_arm_name1, col_arm_name2) in collision_names:
                        if arm_chain.check_colliding_links(col_arm_name1, col_arm_name2):
                            if verbose: print(f'[check_grasp_feasible] arm self-collision: {col_arm_name1} and {col_arm_name2}')
                            grasps[arm_key] = None
                            break
                    if grasps[arm_key] is None: continue
                
                    # check arm-gripper collision
                    _, collision_names = self.gripper_col_manager.in_collision_other(self.arm_col_manager_buffered, return_names=True)
                    for (col_gripper_name, col_arm_name) in collision_names:
                        if col_gripper_name != 'ft_sensor' and col_arm_name != arm_chain.get_eef_link_name():
                            # bypass wrist intersection for yumi since gripper is panda and arm is yumi
                            if self.arm_type == 'yumi' and col_arm_name in ['yumi_link_6', 'yumi_link_5']:
                                continue
                            if verbose: print(f'[check_grasp_feasible] arm-gripper collision: {col_gripper_name} and {col_arm_name}')
                            grasps[arm_key] = None
                            break
                    if grasps[arm_key] is None: continue

                    # Saves the arm position, euler angles and joint angles for the grasp
                    if motion_type == 'move':
                        grasps[arm_key][timestep].arm_pos = arm_chain.base_pos
                        grasps[arm_key][timestep].arm_euler = arm_chain.base_euler
                        grasps[arm_key][timestep].arm_q = arm_q
                        grasps[arm_key][timestep].arm_key = arm_key # Append arm tag for hardware filtering!
                    elif motion_type == 'hold':
                        grasps[arm_key].arm_pos = arm_chain.base_pos
                        grasps[arm_key].arm_euler = arm_chain.base_euler
                        grasps[arm_key].arm_q = arm_q
                        grasps[arm_key].arm_key = arm_key # Append arm tag for hardware filtering!
                    else:
                        raise NotImplementedError

                if all(grasp is None for grasp in grasps.values()):
                    return None

        finally:
            # --- FIX 1 (CONTINUED) ---
            # Guarantee the part is reset for the next grasp evaluation
            self.part_col_manager.set_transform(part_id, self.part_final_transforms[part_id])
            # -------------------------  
        '''
        Check retract grasp reachability
        '''
        # This one is difficult to change, this computes the approach before getting to the part (not the same as the path)
        for arm_key in self.arm_chains.keys():
            if grasps[arm_key] is None: continue
            
            motion_type = arm_key.split('_')[0]
            if motion_type == 'move':
                grasps[arm_key][0] = self.compute_retract_grasp(grasps[arm_key][0], arm_key)
                if grasps[arm_key][0].arm_q_retract is None:
                    grasps[arm_key] = None
                else:
                    for i in range(1, len(grasps[arm_key])):
                        grasps[arm_key][i].pos_retract = grasps[arm_key][0].pos_retract
                        grasps[arm_key][i].arm_q_retract = grasps[arm_key][0].arm_q_retract
            elif motion_type == 'hold':
                grasps[arm_key] = self.compute_retract_grasp(grasps[arm_key], arm_key)
                if grasps[arm_key].arm_q_retract is None:
                    grasps[arm_key] = None
                    
        if all(grasp is None for grasp in grasps.values()):
            return None
        
        '''
        Check hold grasps - move parts collision
        '''
        for arm_key in self.arm_chains.keys():
            if 'hold' not in arm_key or grasps[arm_key] is None: continue

            gripper_pos, gripper_quat, open_ratio = grasps[arm_key].pos, grasps[arm_key].quat, grasps[arm_key].open_ratio
            gripper_transforms = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos, gripper_quat, np.eye(4), min(open_ratio + 0.05, 1.0)) 
            self.apply_transforms_to_col_manager(self.gripper_col_manager, gripper_transforms)
            self.apply_transforms_to_col_manager(self.gripper_col_manager_buffered, gripper_transforms)

            arm_chain = self.arm_chains[arm_key]
            arm_q = grasps[arm_key].arm_q
            arm_transforms = get_arm_meshes_transforms(self.arm_meshes_buffered, arm_chain, arm_q)
            self.apply_transforms_to_col_manager(self.arm_col_manager_buffered, arm_transforms)

            skip_gripper_fcl = False
            for part_id_i in self.part_ids:
                path = self.G_preced.nodes[part_id_i]['path']
                if path is None: continue

                part_transforms_i = get_transform_from_path(path, n_sample=n_timestep)
                for part_transform in part_transforms_i[1:]:
                    part_final_transforms = self.part_final_transforms.copy()
                    part_final_transforms[part_id_i] = part_transform
                    self.apply_transforms_to_col_manager(self.part_col_manager, part_final_transforms)


                    # check gripper-part collision (Bypassed if our math gate is True!)
                    if not skip_gripper_fcl:
                        _, objs_in_collision = self.gripper_col_manager_buffered.in_collision_other(self.part_col_manager, return_names=True)
                        for obj_pair in objs_in_collision:
                            if part_id_i in obj_pair:
                                parts_in_collision_hold[arm_key]['move'].add(part_id_i)
                                break
                    if part_id_i in parts_in_collision_hold[arm_key]['move']: break
                    
                    # check arm-part collision
                    _, objs_in_collision = self.arm_col_manager_buffered.in_collision_other(self.part_col_manager, return_names=True)
                    for obj_pair in objs_in_collision:
                        if part_id_i in obj_pair:
                            parts_in_collision_hold[arm_key]['move'].add(part_id_i)
                            break
                    if part_id_i in parts_in_collision_hold[arm_key]['move']: break
        
        if all(grasp is None for grasp in grasps.values()):
            return None
        
        '''
        Assign results
        '''
        for arm_key in self.arm_chains.keys():
            if grasps[arm_key] is None: continue
            
            motion_type = arm_key.split('_')[0]
            if motion_type == 'move':
                for grasp in grasps[arm_key]:
                    grasp.parts_in_collision_move = list(parts_in_collision_move[arm_key])
            elif motion_type == 'hold':
                grasps[arm_key].parts_in_collision_hold['move'] = list(parts_in_collision_hold[arm_key]['move'])
                grasps[arm_key].parts_in_collision_hold['fix'] = list(parts_in_collision_hold[arm_key]['fix'])
            
        return grasps

    ## Previous Version
    # def compute_contact_points(self, grasp, part_id, n_sample=1000):
    #     part_mesh = self.part_meshes[part_id].copy()
    #     part_mesh.apply_transform(self.part_final_transforms[part_id])

    #     gripper_pos, gripper_quat, open_ratio = grasp.pos, grasp.quat, grasp.open_ratio
    #     gripper_finger_meshes = {name: mesh.copy() for name, mesh in self.gripper_meshes_visual.items() if name in get_gripper_finger_names(self.gripper_type)}
    #     gripper_finger_meshes = transform_gripper_meshes(self.gripper_type, gripper_finger_meshes, gripper_pos, gripper_quat, np.eye(4), open_ratio - 0.01) # NOTE: 0.01 for slight penetration

    #     grasp_info = get_grasp_info_from_gripper_state(self.gripper_type, grasp.pos, grasp.quat, grasp.open_ratio)

    #     contact_points = []
    #     for name, mesh in gripper_finger_meshes.items():
    #         assert 'left' in name or 'right' in name
    #         l2r_direction = grasp_info['l2r_direction'] if 'left' in name else -grasp_info['l2r_direction']
    #         if self.arm_type == 'panda': l2r_direction = -l2r_direction # TODO: fix bug for panda!
    #         gripper_surface_points, _ = sample_points_with_normal_alignment(mesh, l2r_direction, n_sample)
    #         # trimesh.Scene([mesh, trimesh.PointCloud(gripper_surface_points, color=[255,0,0])]).show()
    #         # gripper_surface_points = mesh.sample(n_sample)
    #         contact_points.extend(gripper_surface_points[part_mesh.contains(gripper_surface_points)])

    #     grasp.contact_points = contact_points
    #     return grasp

    def compute_contact_points(self, grasp, part_id, n_sample=1000):
        # 1. NO MORE COPYING THE PART MESH! (Fixes the BVH rebuild bottleneck)
        # We use the raw part mesh and its pre-built spatial tree
        part_mesh = self.part_meshes[part_id]
        part_transform = self.part_final_transforms[part_id]
        inv_part_transform = np.linalg.inv(part_transform)

        gripper_pos, gripper_quat, open_ratio = grasp.pos, grasp.quat, grasp.open_ratio
        grasp_info = get_grasp_info_from_gripper_state(self.gripper_type, grasp.pos, grasp.quat, grasp.open_ratio)
        
        finger_names = get_gripper_finger_names(self.gripper_type)
        finger_visuals = {name: self.gripper_meshes_visual[name] for name in finger_names}
        
        # We only generate the 4x4 matrices, we DO NOT physically move the meshes
        finger_transforms = get_gripper_meshes_transforms(self.gripper_type, finger_visuals, gripper_pos, gripper_quat, np.eye(4), open_ratio - 0.01)

        # 2. Caching mechanism to avoid repeated Trimesh surface sampling
        if not hasattr(self, '_cached_finger_points'):
            self._cached_finger_points = {}

        contact_points = []
        for name in finger_names:
            l2r_direction = grasp_info['l2r_direction'] if 'left' in name else -grasp_info['l2r_direction']
            # if self.arm_type == 'panda': l2r_direction = -l2r_direction
            if self.gripper_type == 'panda': l2r_direction = -l2r_direction 

            matrix = finger_transforms[name]

            # Sample the raw mesh ONCE and cache it forever for this worker
            if name not in self._cached_finger_points:
                raw_mesh = finger_visuals[name]
                # Calculate local direction by inverting the rotation matrix
                local_dir = matrix[:3, :3].T @ l2r_direction
                raw_pts, _ = sample_points_with_normal_alignment(raw_mesh, local_dir, n_sample)
                self._cached_finger_points[name] = raw_pts

            # Mathematically snap the cached points to the current global grasp pose
            raw_pts = self._cached_finger_points[name]
            pts_hom = np.hstack((raw_pts, np.ones((len(raw_pts), 1))))
            global_pts = (matrix @ pts_hom.T).T[:, :3]

            # 3. Mathematically snap the global points to the part's spatial BVH frame
            local_to_part_pts = (inv_part_transform @ np.hstack((global_pts, np.ones((len(global_pts), 1)))).T).T[:, :3]
            
            # Instant lookup (BVH tree remains completely untouched and cached!)
            inside_mask = part_mesh.contains(local_to_part_pts)
            contact_points.extend(global_pts[inside_mask])

        grasp.contact_points = contact_points
        return grasp

    def compute_retract_grasp(self, grasp, arm_type):
        grasp = super().compute_retract_grasp(grasp)
        gripper_pos_retract, gripper_ori_retract = grasp.pos_retract, get_ik_target_orientation(self.arm_chains[arm_type], self.gripper_type, grasp.quat)
        grasp.arm_q_retract, ik_success = self.arm_chains[arm_type].inverse_kinematics(target_position=gripper_pos_retract, target_orientation=gripper_ori_retract, orientation_mode='all', initial_position=grasp.arm_q, optimizer=self.ik_optimizer, regularization_parameter=self.ik_regularization)
        if not ik_success: grasp.arm_q_retract = None
        return grasp
    
    def generate_grasps(self, part_id, max_n_grasp=None, n_proc=1, verbose=False):
        grasps_cand = []
        grasp_id = 0

        part_mesh = self.part_meshes[part_id].copy()
        part_mesh.apply_transform(self.part_final_transforms[part_id])

        collision_meshes = []
        # for part_after in self.G_preced.nodes[part_id]['parts_after']: # NOTE: disabled due to slowing down
        #     collision_meshes.append(self.part_meshes[part_after].copy().apply_transform(self.part_final_transforms[part_after]))

        # compute antipodal points
        antipodal_pairs = compute_antipodal_pairs(part_mesh, sample_budget=self.n_surface_pt, antipodal_thres=self.antipodal_thres, collision_meshes=collision_meshes)
        for antipodal_points in antipodal_pairs:
            open_ratio = get_gripper_open_ratio(self.gripper_type, antipodal_points)
            if open_ratio is None or open_ratio > 0.95: continue

            # compute grasps
            for antipodal_points_i in [antipodal_points]:
            # for antipodal_points_i in [antipodal_points, antipodal_points[::-1]]: # NOTE: more grasps but slower
                gripper_pos_list, gripper_quat_list = generate_gripper_states(self.gripper_type, antipodal_points_i, open_ratio, self.n_angle, offset_delta=self.offset_delta)
                for gripper_pos, gripper_quat in zip(gripper_pos_list, gripper_quat_list):
                    grasp = Grasp(part_id, grasp_id, gripper_pos, gripper_quat, open_ratio)
                    grasp_id += 1
                    grasps_cand.append(grasp)

        # calculate gripper-part contact area
        grasps_cand_new = []
        args = [(grasp, part_id, self.n_surface_pt) for grasp in grasps_cand]
        for grasp in parallel_execute(self.compute_contact_points, args, num_proc=n_proc, show_progress=verbose, desc='contact area computation'):
            if len(grasp.contact_points) == 0:
                continue
            grasps_cand_new.append(grasp)
        grasps_cand = grasps_cand_new

        # check grasp feasibility
        grasps = []
        args = [(grasp, part_id, False if n_proc > 1 else verbose) for grasp in grasps_cand]
        for grasp in parallel_execute(self.check_grasp_feasible, args, num_proc=n_proc, show_progress=verbose, desc='grasp generation'):
            if grasp is not None:
                grasps.append(grasp)

        # transform from [{'move': grasp_move, 'hold': grasp_hold}, ...] to {'move': [grasp_move, ...], 'hold': [grasp_hold, ...]}
        grasps_new = {'move': [], 'hold': []}
        for grasp in grasps:
            if grasp['move'] is not None:
                grasps_new['move'].append(grasp['move'])
            if grasp['hold'] is not None:
                grasps_new['hold'].append(grasp['hold'])
        grasps = grasps_new

        # limit number of grasps
        if max_n_grasp is not None:
            random_move_indices = np.random.choice(len(grasps['move']), min(max_n_grasp, len(grasps['move'])), replace=False)
            grasps['move'] = [grasps['move'][i] for i in random_move_indices]
            grasps['hold'] = np.random.choice(grasps['hold'], min(max_n_grasp, len(grasps['hold'])), replace=False).tolist()

        if verbose:
            print(f'[generate_grasps] {len(grasps["move"])} move grasps and {len(grasps["hold"])} hold grasps generated for part {part_id}')
        
        return grasps

    ## Previous Version
    # def new_generate_grasps(self, part_id, max_n_grasp=None, n_proc=1, verbose=False):
    #     grasps_cand = []
    #     grasp_id = 0

    #     part_mesh = self.part_meshes[part_id].copy()
    #     part_mesh.apply_transform(self.part_final_transforms[part_id])

    #     collision_meshes = []
    #     # for part_after in self.G_preced.nodes[part_id]['parts_after']: # NOTE: disabled due to slowing down
    #     #     collision_meshes.append(self.part_meshes[part_after].copy().apply_transform(self.part_final_transforms[part_after]))

    #     # compute antipodal points
    #     antipodal_pairs = compute_antipodal_pairs(part_mesh, sample_budget=self.n_surface_pt, antipodal_thres=self.antipodal_thres, collision_meshes=collision_meshes)
    #     for antipodal_points in antipodal_pairs:
    #         open_ratio = get_gripper_open_ratio(self.gripper_type, antipodal_points)
    #         if open_ratio is None or open_ratio > 0.95: continue

    #         # compute grasps
    #         for antipodal_points_i in [antipodal_points]:
    #         # for antipodal_points_i in [antipodal_points, antipodal_points[::-1]]: # NOTE: more grasps but slower
    #             gripper_pos_list, gripper_quat_list = generate_gripper_states(self.gripper_type, antipodal_points_i, open_ratio, self.n_angle, offset_delta=self.offset_delta)
    #             for gripper_pos, gripper_quat in zip(gripper_pos_list, gripper_quat_list):
    #                 grasp = Grasp(part_id, grasp_id, gripper_pos, gripper_quat, open_ratio)
    #                 grasp_id += 1
    #                 grasps_cand.append(grasp)

    #     # calculate gripper-part contact area
    #     grasps_cand_new = []
    #     args = [(grasp, part_id, self.n_surface_pt) for grasp in grasps_cand]
    #     for grasp in parallel_execute(self.compute_contact_points, args, num_proc=n_proc, show_progress=verbose, desc='contact area computation'):
    #         if len(grasp.contact_points) == 0:
    #             continue
    #         grasps_cand_new.append(grasp)
    #     grasps_cand = grasps_cand_new

    #     # check grasp feasibility (NEW)
    #     grasps_new = {'move': [], 'hold': []}
        
    #     if max_n_grasp is not None:
    #         # we shuffle before evaluating feasibility to preserve equivalnece
    #         np.random.shuffle(grasps_cand)
            
    #         # separate to chunks (?)
    #         chunk_size = max_n_grasp * 3 
            
    #         for i in range(0, len(grasps_cand), chunk_size):
    #             chunk = grasps_cand[i : i + chunk_size]
    #             args = [(grasp, part_id, False if n_proc > 1 else verbose) for grasp in chunk]
                
    #             # run same parallel execution 
    #             for grasp in parallel_execute(self.check_grasp_feasible, args, num_proc=n_proc, show_progress=verbose, desc=f'grasp generation (batch {i//chunk_size + 1})'):
    #                 if grasp is not None:
    #                     if grasp['move'] is not None:
    #                         grasps_new['move'].append(grasp['move'])
    #                     if grasp['hold'] is not None:
    #                         grasps_new['hold'].append(grasp['hold'])
                
    #             # early exit (we only register feasible grasps until we get maximum permissible number)
    #             if len(grasps_new['move']) >= max_n_grasp and len(grasps_new['hold']) >= max_n_grasp:
    #                 break
    #     else:
    #         # Standard execution if no limit is provided
    #         args = [(grasp, part_id, False if n_proc > 1 else verbose) for grasp in grasps_cand]
    #         for grasp in parallel_execute(self.check_grasp_feasible, args, num_proc=n_proc, show_progress=verbose, desc='grasp generation'):
    #             if grasp is not None:
    #                 if grasp['move'] is not None:
    #                     grasps_new['move'].append(grasp['move'])
    #                 if grasp['hold'] is not None:
    #                     grasps_new['hold'].append(grasp['hold'])

    #     grasps = grasps_new

    #     # limit number of grasps (Exact cutoff, as our final batch might have slightly overshot)
    #     if max_n_grasp is not None:
    #         random_move_indices = np.random.choice(len(grasps['move']), min(max_n_grasp, len(grasps['move'])), replace=False)
    #         grasps['move'] = [grasps['move'][i] for i in random_move_indices]
    #         grasps['hold'] = np.random.choice(grasps['hold'], min(max_n_grasp, len(grasps['hold'])), replace=False).tolist()

    #     if verbose:
    #         print(f'[generate_grasps] {len(grasps["move"])} move grasps and {len(grasps["hold"])} hold grasps generated for part {part_id}')
        
    #     return grasps

    def new_generate_grasps(self, part_id, max_n_grasp=None, n_proc=1, verbose=False):
            grasps_cand = []
            grasp_id = 0
    
            part_mesh = self.part_meshes[part_id].copy()
            part_mesh.apply_transform(self.part_final_transforms[part_id])
    
            collision_meshes = []
            # for part_after in self.G_preced.nodes[part_id]['parts_after']: # NOTE: disabled due to slowing down
            #     collision_meshes.append(self.part_meshes[part_after].copy().apply_transform(self.part_final_transforms[part_after]))
    
            # compute antipodal points
            antipodal_pairs = compute_antipodal_pairs(part_mesh, sample_budget=self.n_surface_pt, antipodal_thres=self.antipodal_thres, collision_meshes=collision_meshes)
            for antipodal_points in antipodal_pairs:
                open_ratio = get_gripper_open_ratio(self.gripper_type, antipodal_points)
                if open_ratio is None or open_ratio > 0.95: continue
    
                # compute grasps
                for antipodal_points_i in [antipodal_points]:
                # for antipodal_points_i in [antipodal_points, antipodal_points[::-1]]: # NOTE: more grasps but slower
                    gripper_pos_list, gripper_quat_list = generate_gripper_states(self.gripper_type, antipodal_points_i, open_ratio, self.n_angle, offset_delta=self.offset_delta)
                    for gripper_pos, gripper_quat in zip(gripper_pos_list, gripper_quat_list):
                        grasp = Grasp(part_id, grasp_id, gripper_pos, gripper_quat, open_ratio)
                        grasp_id += 1
                        grasps_cand.append(grasp)
    
            # check grasp feasibility (NEW)
            grasps_new = {'move': [], 'hold': []}
            print(f'[new_generate_grasps] {len(grasps_cand)} candidate grasps generated for part {part_id}')
            if max_n_grasp is not None:
                # we shuffle before evaluating feasibility to preserve equivalnece
                np.random.shuffle(grasps_cand)
                
                # separate to chunks (?)
                chunk_size = max_n_grasp * 3 
                total_skips, total_calls = 0, 0
                for i in range(0, len(grasps_cand), chunk_size):
                    chunk = grasps_cand[i : i + chunk_size]

                    args = [(grasp, part_id, False if n_proc > 1 else verbose) for grasp in chunk]

                    
                    # run same parallel execution 
                    for grasp_res, stats in parallel_execute(self.check_grasp_feasible, args, num_proc=n_proc, show_progress=verbose, desc=f'grasp generation (batch {i//chunk_size + 1})'):
                        total_skips += stats[0]
                        total_calls += stats[1]
                        
                        if grasp_res is not None:
                            for arm_key in self.arm_chains.keys():
                                if grasp_res[arm_key] is not None:
                                    motion_type = arm_key.split('_')[0]
                                    
                                    # --- FIX: UNIQUE GRASP IDS FOR YUMI ---
                                    grasp_variant = grasp_res[arm_key]
                                    if isinstance(grasp_variant, list):
                                        for g in grasp_variant:
                                            # Append the arm string so 64 becomes "64_move_right"
                                            g.grasp_id = f"{g.grasp_id}_{arm_key}"
                                    else:
                                        grasp_variant.grasp_id = f"{grasp_variant.grasp_id}_{arm_key}"
                                    # ----------------------------------------
                                    
                                    grasps_new[motion_type].append(grasp_variant)
            
                    
                    # early exit (we only register feasible grasps until we get maximum permissible number)
                    if len(grasps_new['move']) >= max_n_grasp and len(grasps_new['hold']) >= max_n_grasp:
                        break
            else:
                # Standard execution if no limit is provided
                total_skips, total_calls = 0, 0
                args = [(grasp, part_id, False if n_proc > 1 else verbose) for grasp in grasps_cand]
                for grasp_res, stats in parallel_execute(self.check_grasp_feasible, args, num_proc=n_proc, show_progress=verbose, desc='grasp generation'):
                    total_skips += stats[0]
                    total_calls += stats[1]
                    if grasp_res is not None:
                        for arm_key in self.arm_chains.keys():
                            if grasp_res[arm_key] is not None:
                                motion_type = arm_key.split('_')[0]
                                
                                # --- FIX: UNIQUE GRASP IDS FOR YUMI ---
                                grasp_variant = grasp_res[arm_key]
                                if isinstance(grasp_variant, list):
                                    for g in grasp_variant:
                                        # Append the arm string so 64 becomes "64_move_right"
                                        g.grasp_id = f"{g.grasp_id}_{arm_key}"
                                else:
                                    grasp_variant.grasp_id = f"{grasp_variant.grasp_id}_{arm_key}"
                                # ----------------------------------------
                                
                                grasps_new[motion_type].append(grasp_variant)
    
            grasps = grasps_new
    
            # limit number of grasps (Exact cutoff, as our final batch might have slightly overshot)
            if max_n_grasp is not None:
                # 1. Extract base IDs from BOTH lists
                move_base_ids = set([str(g[0].grasp_id).split('_')[0] for g in grasps['move']])
                hold_base_ids = set([str(g.grasp_id).split('_')[0] for g in grasps['hold']])
                
                # 2. Categorize the IDs
                shared_ids = list(move_base_ids.intersection(hold_base_ids))
                move_only_ids = list(move_base_ids - hold_base_ids)
                hold_only_ids = list(hold_base_ids - move_base_ids)
                
                # 3. Shuffle each category independently
                np.random.shuffle(shared_ids)
                np.random.shuffle(move_only_ids)
                np.random.shuffle(hold_only_ids)
                
                # 4. Fill the budgets: Prioritize shared pairs first, then pad with specialized grips
                selected_move = set((shared_ids + move_only_ids)[:max_n_grasp])
                selected_hold = set((shared_ids + hold_only_ids)[:max_n_grasp])
                
                # 5. Safely slice the original dictionaries
                grasps['move'] = [g for g in grasps['move'] if str(g[0].grasp_id).split('_')[0] in selected_move][:max_n_grasp]
                grasps['hold'] = [g for g in grasps['hold'] if str(g.grasp_id).split('_')[0] in selected_hold][:max_n_grasp]

            if verbose:
                print(f'[generate_grasps] {len(grasps["move"])} move grasps and {len(grasps["hold"])} hold grasps generated for part {part_id}')
            
            return grasps, (total_skips, total_calls)
    

    
    def generate_grasps_all(self, max_n_grasp=None, n_proc=1, verbose=False):
        grasps = {part_id: [] for part_id in self.part_ids}
        args = [(part_id, max_n_grasp, max(n_proc // len(self.part_ids), 1), False) for part_id in self.part_ids]
        global_skips, global_calls = 0, 0
        for res, ret_arg in parallel_execute(self.new_generate_grasps, args, num_proc=min(n_proc, len(self.part_ids)), return_args=True, show_progress=verbose, desc='grasp generation'):
            grasps_i, stats_i = res
            part_id = ret_arg[0]
            grasps[part_id] = grasps_i
            global_skips += stats_i[0]
            global_calls += stats_i[1]
            # self.visualize_grasps([g[0] for g in grasps_i['move']] + grasps_i['hold'])
        
        if verbose:
            for part_id, grasps_i in grasps.items():
                print(f'[generate_grasps_all] {len(grasps_i["move"])} move grasps and {len(grasps_i["hold"])} hold grasps generated for part {part_id}')

        return grasps, (global_skips, global_calls)

    # Version with visualizer
    # def generate_grasps_all(self, max_n_grasp=None, n_proc=1, verbose=False):
            
        #     # ==========================================
        #     # --- WORKCELL CONFIGURATION VISUALIZER ---
        #     # ==========================================
        #     print("\n[VISUALIZER] Rendering Workcell Layout...")
        #     scene_meshes = []
            
        #     # 1. Add Ground
        #     if hasattr(self, 'ground_mesh') and self.ground_mesh is not None:
        #         ground = self.ground_mesh.copy()
        #         ground.visual.face_colors = [200, 200, 200, 100] 
        #         scene_meshes.append(ground)
    
        #     # 2. Add ACCURATE Fixture Packing Limits (Green)
        #     from planning.robot.workcell import get_fixture_min_y, get_max_bin_size_blocking
        #     min_y = get_fixture_min_y(self.arm_type)
        #     max_bin_blocking = get_max_bin_size_blocking(self.arm_type)
            
        #     # The box starts exactly at min_y and grows in +Y towards the robot
        #     box_min = np.array([-max_bin_blocking[0] / 2, min_y, 0.0])
        #     box_max = np.array([max_bin_blocking[0] / 2, min_y + max_bin_blocking[1], 10.0])
            
        #     accurate_fixture_box = trimesh.creation.box(bounds=[box_min, box_max])
        #     accurate_fixture_box.visual.face_colors = [0, 255, 0, 150]
        #     scene_meshes.append(accurate_fixture_box)
            
        #     # 3. Add Assembly Parts at Assembly Center (Blue)
        #     for pid, p_mesh in self.part_meshes.items():
        #         mesh = p_mesh.copy()
        #         mesh.apply_transform(self.part_final_transforms[pid])
        #         mesh.visual.face_colors = [0, 0, 255, 255]
        #         scene_meshes.append(mesh)
                
        #     # 4. Add the Robot at its resting pose (Red)
        #     arm_chain = self.arm_chains.get('move_right', self.arm_chains.get('move', list(self.arm_chains.values())[0]))
        #     arm_q = arm_chain.active_to_full(arm_chain.rest_q)
        #     arm_transforms = get_arm_meshes_transforms(self.arm_meshes, arm_chain, arm_q)
            
        #     for name, transform in arm_transforms.items():
        #         mesh = self.arm_meshes[name].copy()
        #         mesh.apply_transform(transform)
        #         mesh.visual.face_colors = [255, 0, 0, 150] 
        #         scene_meshes.append(mesh)
                
        #     # Standard Pyglet viewer
        #     trimesh.Scene(scene_meshes).show()
            
        #     print("Visualizer closed. Exiting script so you can tune workcell.py...")
        #     import sys; sys.exit(0)
        #     # ==========================================
    
        #     grasps = {part_id: [] for part_id in self.part_ids}
        #     args = [(part_id, max_n_grasp, max(n_proc // len(self.part_ids), 1), verbose) for part_id in self.part_ids]
        #     for grasps_i, ret_arg in parallel_execute(self.new_generate_grasps, args, num_proc=min(n_proc, len(self.part_ids)), return_args=True, show_progress=verbose, desc='grasp generation'):
        #         part_id = ret_arg[0]
        #         grasps[part_id] = grasps_i
            
        #     if verbose:
        #         for part_id, grasps_i in grasps.items():
        #             print(f'[generate_grasps_all] {len(grasps_i["move"])} move grasps and {len(grasps_i["hold"])} hold grasps generated for part {part_id}')
    
        #     return grasps
    
    def check_grasp_id_pair_feasible_batch(self, grasp_move, grasps_hold, verbose=False):
        grasp_id_pairs = []
        part_move, part_hold = grasp_move[0].part_id, grasps_hold[0].part_id

        physical_move = grasp_move[0].arm_key.split('_')[1] if hasattr(grasp_move[0], 'arm_key') and '_' in grasp_move[0].arm_key else 'move'

        interlock_col_manager = trimesh.collision.CollisionManager()
        finger_meshes = {name: mesh.copy() for name, mesh in self.gripper_meshes.items() if name in get_gripper_finger_names(self.gripper_type)}

        transforms_move = []
        for i, grasp_move_i in enumerate(grasp_move):
            if part_hold in grasp_move_i.parts_in_collision_move: return (part_move, part_hold), []

            gripper_pos_move, gripper_quat_move, open_ratio_move = grasp_move_i.pos, grasp_move_i.quat, grasp_move_i.open_ratio
            gripper_transforms_move = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos_move, gripper_quat_move, np.eye(4), open_ratio_move)
            gripper_transforms_move_open = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos_move, gripper_quat_move, np.eye(4), min(open_ratio_move + RETRACT_OPEN_RATIO, 1.0))
            gripper_transforms_move_open = {k + '_open': v for k, v in gripper_transforms_move_open.items()}
            arm_transforms_move = get_arm_meshes_transforms(self.arm_meshes_buffered, self.arm_chains[grasp_move_i.arm_key], grasp_move_i.arm_q)
            transforms_move.append({**gripper_transforms_move, **gripper_transforms_move_open, **arm_transforms_move})

            if i == 0:
                finger_meshes_move = {name: mesh.copy().apply_transform(gripper_transforms_move[name]) for name, mesh in finger_meshes.items()}
                if CHECK_GRIPPERS_INTERLOCK:
                    interlock_col_manager.add_object('gripper_move', trimesh.util.concatenate(list(finger_meshes_move.values())).convex_hull)

        for i, grasp_hold in enumerate(grasps_hold):
            if part_move in grasp_hold.parts_in_collision_hold['move']: continue

            physical_hold = grasp_hold.arm_key.split('_')[1] if hasattr(grasp_hold, 'arm_key') and '_' in grasp_hold.arm_key else 'hold'
            if physical_move == physical_hold:
                continue

            gripper_pos_hold, gripper_quat_hold, open_ratio_hold = grasp_hold.pos, grasp_hold.quat, grasp_hold.open_ratio
            gripper_transforms_hold = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos_hold, gripper_quat_hold, np.eye(4), open_ratio_hold)
            gripper_transforms_hold_open = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos_hold, gripper_quat_hold, np.eye(4), min(open_ratio_hold + RETRACT_OPEN_RATIO, 1.0))
            gripper_transforms_hold_open = {k + '_open': v for k, v in gripper_transforms_hold_open.items()}
            arm_transforms_hold = get_arm_meshes_transforms(self.arm_meshes, self.arm_chains[grasp_hold.arm_key], grasp_hold.arm_q)  # use unbuffered arm meshes
            self.apply_transforms_to_col_manager(self.col_manager_hold_buffered, {**gripper_transforms_hold, **gripper_transforms_hold_open, **get_arm_meshes_transforms(self.arm_meshes_buffered, self.arm_chains[grasp_hold.arm_key], grasp_hold.arm_q)})
            self.apply_transforms_to_col_manager(self.col_manager_hold, {**gripper_transforms_hold, **gripper_transforms_hold_open, **arm_transforms_hold})  # unbuffered

            # check move-hold collision (buffered move vs unbuffered hold for less conservative check)
            in_collision = False
            for transform_move in transforms_move:
                self.apply_transforms_to_col_manager(self.col_manager_move_buffered, transform_move)
                
                # Only do the torso revision checks on Yumi, not the other arms since theres no need for it and slows down
                if self.arm_type == 'yumi':
                    # Heavy exhaustive check to filter shared torso overlaps
                    is_col, collision_names = self.col_manager_move_buffered.in_collision_other(self.col_manager_hold, return_names=True)
                    if is_col:
                        real_collisions = []
                        for pair in collision_names:
                            # ignore exact torso-on-torso overlap
                            if pair[0] == 'yumi_body' and pair[1] == 'yumi_body': continue
                            # allow shoulders to touch the torso
                            if 'yumi_body' in pair and any(link in pair for link in ['yumi_link_1', 'yumi_link_2']): continue
                            real_collisions.append(pair)
                        
                        if len(real_collisions) > 0:
                            if verbose: print(f'[check_grasp_id_pair_feasible_batch] move-hold collision: {real_collisions[0]}')
                            in_collision = True
                            break
                else:
                    # Lightning-fast short-circuit check for Panda/UR5e/xArm7
                    if self.col_manager_move_buffered.in_collision_other(self.col_manager_hold):
                        if verbose: print('[check_grasp_id_pair_feasible_batch] move-hold collision')
                        in_collision = True
                        break
                # ------------------------------------
            if in_collision: continue

            # check if gripper_move and gripper_hold form an interlock by checking convex hull collision
            if CHECK_GRIPPERS_INTERLOCK:
                if 'gripper_hold' in interlock_col_manager._objs: interlock_col_manager.remove_object('gripper_hold')
                finger_meshes_hold = {name: mesh.copy().apply_transform(gripper_transforms_hold[name]) for name, mesh in finger_meshes.items()}
                interlock_col_manager.add_object('gripper_hold', trimesh.util.concatenate(list(finger_meshes_hold.values())).convex_hull)
                if interlock_col_manager.in_collision_internal():
                    if verbose: print('[check_grasp_id_pair_feasible_batch] interlock')
                    continue

            grasp_id_pairs.append((grasp_move[0].grasp_id, grasp_hold.grasp_id))
        
        return (part_move, part_hold), grasp_id_pairs

    def check_hold_hold_pair_feasible_batch(self, grasps_hold_left, grasps_hold_right, verbose=False):
        """
        Evaluates pairs of static hold grasps to ensure the Left Arm and Right Arm 
        can simultaneously grip the base part without colliding.
        """
        grasp_id_pairs = []
        if len(grasps_hold_left) == 0 or len(grasps_hold_right) == 0:
            return grasp_id_pairs

        part_id = grasps_hold_left[0].part_id
        interlock_col_manager = trimesh.collision.CollisionManager()
        finger_meshes = {name: mesh.copy() for name, mesh in self.gripper_meshes.items() if name in get_gripper_finger_names(self.gripper_type)}

        # Pre-calculate transforms and buffered managers for the LEFT arm
        transforms_left = []
        for i, grasp_l in enumerate(grasps_hold_left):
            if len(grasp_l.parts_in_collision_hold['fix']) > 0:
                continue
            # Ensure physical side is explicitly left
            physical_l = grasp_l.arm_key.split('_')[1] if hasattr(grasp_l, 'arm_key') and '_' in grasp_l.arm_key else 'left'
            if physical_l != 'left': continue

            gripper_pos, gripper_quat, open_ratio = grasp_l.pos, grasp_l.quat, grasp_l.open_ratio
            gripper_transforms = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos, gripper_quat, np.eye(4), open_ratio)
            gripper_transforms_open = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos, gripper_quat, np.eye(4), min(open_ratio + RETRACT_OPEN_RATIO, 1.0))
            gripper_transforms_open = {k + '_open': v for k, v in gripper_transforms_open.items()}
            arm_transforms = get_arm_meshes_transforms(self.arm_meshes_buffered, self.arm_chains[grasp_l.arm_key], grasp_l.arm_q)
            transforms_left.append({**gripper_transforms, **gripper_transforms_open, **arm_transforms})

            if i == 0:
                finger_meshes_l = {name: mesh.copy().apply_transform(gripper_transforms[name]) for name, mesh in finger_meshes.items()}
                if CHECK_GRIPPERS_INTERLOCK:
                    interlock_col_manager.add_object('gripper_left', trimesh.util.concatenate(list(finger_meshes_l.values())).convex_hull)

        # Cross-reference against the RIGHT arm
        for i, grasp_r in enumerate(grasps_hold_right):
            if len(grasp_r.parts_in_collision_hold['fix']) > 0:
                continue
            physical_r = grasp_r.arm_key.split('_')[1] if hasattr(grasp_r, 'arm_key') and '_' in grasp_r.arm_key else 'right'
            if physical_r != 'right': continue

            gripper_pos, gripper_quat, open_ratio = grasp_r.pos, grasp_r.quat, grasp_r.open_ratio
            gripper_transforms = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos, gripper_quat, np.eye(4), open_ratio)
            gripper_transforms_open = get_gripper_meshes_transforms(self.gripper_type, self.gripper_meshes, gripper_pos, gripper_quat, np.eye(4), min(open_ratio + RETRACT_OPEN_RATIO, 1.0))
            gripper_transforms_open = {k + '_open': v for k, v in gripper_transforms_open.items()}
            arm_transforms = get_arm_meshes_transforms(self.arm_meshes, self.arm_chains[grasp_r.arm_key], grasp_r.arm_q) # unbuffered
            
            # Use the existing hold managers (repurposing move_buffered for left, hold for right)
            self.apply_transforms_to_col_manager(self.col_manager_hold_buffered, {**gripper_transforms, **gripper_transforms_open, **get_arm_meshes_transforms(self.arm_meshes_buffered, self.arm_chains[grasp_r.arm_key], grasp_r.arm_q)})
            self.apply_transforms_to_col_manager(self.col_manager_hold, {**gripper_transforms, **gripper_transforms_open, **arm_transforms}) 

            in_collision = False
            for transform_l in transforms_left:
                self.apply_transforms_to_col_manager(self.col_manager_move_buffered, transform_l)
                
                # Check Left Arm vs Right Arm collision
                if self.col_manager_move_buffered.in_collision_other(self.col_manager_hold):
                    in_collision = True
                    break
            if in_collision: continue

            # Check interlock
            if CHECK_GRIPPERS_INTERLOCK:
                if 'gripper_right' in interlock_col_manager._objs: interlock_col_manager.remove_object('gripper_right')
                finger_meshes_r = {name: mesh.copy().apply_transform(gripper_transforms[name]) for name, mesh in finger_meshes.items()}
                interlock_col_manager.add_object('gripper_right', trimesh.util.concatenate(list(finger_meshes_r.values())).convex_hull)
                if interlock_col_manager.in_collision_internal():
                    continue

            grasp_id_pairs.append((grasp_l.grasp_id, grasp_r.grasp_id))
        
        return grasp_id_pairs
    
    def filter_grasp_id_pairs_all(self, grasps_all, n_proc=1, verbose=False):
        part_ids = list(grasps_all.keys())
        grasp_id_pairs_all = {}
        handoff_id_pairs_all = {pid: [] for pid in part_ids}
        args_move_hold = []
        for part_move in part_ids:
            for part_hold in part_ids:
                if part_move in self.G_preced.nodes[part_hold]['parts_after']: continue
                grasp_id_pairs_all[(part_move, part_hold)] = []
                if len(grasps_all[part_hold]['hold']) > 0:
                    args_move_hold.extend([(grasp_move, grasps_all[part_hold]['hold'], False if n_proc > 1 else verbose) for grasp_move in grasps_all[part_move]['move']])
        for (part_move, part_hold), grasp_id_pairs in parallel_execute(self.check_grasp_id_pair_feasible_batch, args_move_hold, num_proc=n_proc, show_progress=verbose, desc='grasp pair filtering'):
            grasp_id_pairs_all[(part_move, part_hold)].extend(grasp_id_pairs)

        # Add check for hold-hold pairs
        args_handoff = []
        for part_base in part_ids:
            holds = grasps_all[part_base]['hold']
            holds_left = [g for g in holds if (getattr(g, 'arm_key', 'hold_left').endswith('left'))]
            holds_right = [g for g in holds if (getattr(g, 'arm_key', 'hold_right').endswith('right'))]

            # check feasibility for hold-hold
            if len(holds_left) > 0 and len(holds_right) > 0:
                args_handoff = [([grasp_l], holds_right, False if n_proc > 1 else verbose) for grasp_l in holds_left]
                for grasp_id_pairs in parallel_execute(self.check_hold_hold_pair_feasible_batch, args_handoff, num_proc=n_proc, show_progress=False, desc=f'handoff filtering ({part_base})'):
                    handoff_id_pairs_all[part_base].extend(grasp_id_pairs)
            
        if verbose:
            for part_move, part_hold in grasp_id_pairs_all.keys():
                print(f'[filter_grasp_id_pairs_all] {part_move}-{part_hold}: {len(grasp_id_pairs_all[(part_move, part_hold)])} grasp pairs')
            for part_base, pairs in handoff_id_pairs_all.items():
                print(f'[filter_grasp_id_pairs_all] handoffs on {part_base}: {len(pairs)}')
        return grasp_id_pairs_all, handoff_id_pairs_all
    

def run_grasp_arm_gen(assembly_dir, log_dir, gripper, arm, ft_sensor, seed, n_surface_pt, n_angle, antipodal_thres, ik_optimizer, ik_regularization, offset_delta, reduced_limit, max_n_grasp, num_proc, verbose, use_cython=False):
    asset_folder = os.path.join(project_base_dir, './assets')

    precedence_path = os.path.join(log_dir, 'precedence.pkl')
    if not os.path.exists(precedence_path):
        print(f'[run_grasp_arm_gen] {precedence_path} not found')
        return
    
    with open(precedence_path, 'rb') as fp:
        G_preced = pickle.load(fp)

    has_ft_sensor = {'move': False, 'hold': False}
    if ft_sensor in ['all', 'move']: has_ft_sensor['move'] = True
    if ft_sensor in ['all', 'hold']: has_ft_sensor['hold'] = True

    t_start = time()
    grasp_generator = GraspArmGenerator(asset_folder, assembly_dir, G_preced, gripper, arm, has_ft_sensor,
        seed, n_surface_pt, n_angle, antipodal_thres, ik_optimizer, ik_regularization, offset_delta, reduced_limit, use_cython)

    grasps_all, (fcl_skips, fcl_calls) = grasp_generator.generate_grasps_all(max_n_grasp=max_n_grasp, n_proc=num_proc, verbose=verbose)
    grasp_id_pairs_all, handoff_id_pairs_all = grasp_generator.filter_grasp_id_pairs_all(grasps_all, n_proc=num_proc, verbose=verbose)

    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, 'grasps.pkl'), 'wb') as fp:
            pickle.dump(
                {
                    'gripper': gripper,
                    'arm': arm,
                    'ft_sensor': has_ft_sensor,
                    'grasps': grasps_all, 
                    'grasp_id_pairs': grasp_id_pairs_all,
                    'handoff_id_pairs': handoff_id_pairs_all,
                    'settings': {
                        'n_surface_pt': n_surface_pt,
                        'n_angle': n_angle,
                        'antipodal_thres': antipodal_thres,
                        'optimizer': ik_optimizer,
                        'offset_delta': offset_delta,
                        'max_n_grasp': max_n_grasp
                    }
                }, fp
            )

        success = True
        success_joint = {part_id: False for part_id in grasps_all.keys()}
        with open(os.path.join(log_dir, 'grasp_stats.txt'), 'w') as fp:
            fp.write('--- grasp stats ---\n')
            for part_id, grasps in grasps_all.items():
                
                # --- FIX: EXPLICIT 4-KEY COUNTING ---
                counts = {'move_right': 0, 'move_left': 0, 'hold_right': 0, 'hold_left': 0}
                for g in grasps['move']:
                    # move grasps are lists of timesteps. Extract the tag from the first index!
                    key = getattr(g[0], 'arm_key', 'move_right') if isinstance(g, list) else getattr(g, 'arm_key', 'move_right')
                    if key in counts: counts[key] += 1
                for g in grasps['hold']:
                    # hold grasps are single objects
                    key = getattr(g, 'arm_key', 'hold_left')
                    if key in counts: counts[key] += 1
                
                fp.write(f'part {part_id}: {counts["move_right"]} move_R | {counts["move_left"]} move_L | {counts["hold_right"]} hold_R | {counts["hold_left"]} hold_L\n')
                # ------------------------------------
                
                if len(grasps["move"]) == 0 and len(grasps["hold"]) == 0:
                    success = False
            fp.write('--- grasp pair stats ---\n')
            for (part_move, part_hold), grasp_id_pairs in grasp_id_pairs_all.items():
                fp.write(f'part pair {part_move}-{part_hold}: {len(grasp_id_pairs)}\n')
                if len(grasp_id_pairs) > 0:
                    success_joint[part_move] = True
                    success_joint[part_hold] = True
            fp.write('--- handoff pair stats ---\n')
            for part_base, handoff_pairs in handoff_id_pairs_all.items():
                fp.write(f'part base {part_base}: {len(handoff_pairs)}\n')
        success = success and all(list(success_joint.values()))
        
        stats_path = os.path.join(log_dir, 'stats.json')
        update_json_stats(stats_path, 'grasp_gen', {
            'success': success, 
            'time': round(time() - t_start, 2),
            'fcl_skips': fcl_skips,
            'fcl_calls': fcl_calls,
            'cython_enabled': use_cython
        })


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--assembly-dir', type=str, required=True, help='directory of assembly')
    parser.add_argument('--log-dir', type=str, required=True, help='directory to load precedence and save generated grasps')
    parser.add_argument('--gripper', type=str, default='panda', choices=['panda', 'robotiq-85', 'robotiq-140'], help='gripper type')
    parser.add_argument('--arm', type=str, default='panda')
    parser.add_argument('--ft-sensor', type=str, default='none', choices=['none', 'all', 'move', 'hold'], help='force torque sensor installed')
    parser.add_argument('--max-n-grasp', type=int, default=None, help='maximum number of grasps per part')
    parser.add_argument('--n-surface-pt', type=int, default=200, help='number of surface point samples for generating antipodal pairs')
    parser.add_argument('--n-angle', type=int, default=10, help='number of grasp angle samples')
    parser.add_argument('--antipodal-thres', type=float, default=0.95)
    parser.add_argument('--ik-optimizer', type=str, default='least_squares', help='IK optimizer')
    parser.add_argument('--ik-regularization', type=float, default=1.0, help='IK regularization')
    parser.add_argument('--offset-delta', type=float, default=0.0)
    parser.add_argument('--reduced-limit', type=float, default=0.1, help='reduced joint limit in percentage')
    parser.add_argument('--disable-cython', action='store_true', default=False, help='Disable Cython gatekeeper for baseline testing')
    parser.add_argument('--num-proc', type=int, default=1, help='number of processes')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--verbose', action='store_true', default=False, help='verbose')
    args = parser.parse_args()

    run_grasp_arm_gen(args.assembly_dir, args.log_dir, args.gripper, args.arm, args.ft_sensor, args.seed, args.n_surface_pt, args.n_angle, args.antipodal_thres, args.ik_optimizer, args.ik_regularization, args.offset_delta, args.reduced_limit, args.max_n_grasp, args.num_proc, args.verbose, use_cython=not args.disable_cython)
