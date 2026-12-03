import os
import pickle
import sys
import numpy as np
import argparse
import pandas as pd
import networkx as nx

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
sys.path.insert(0, project_base_dir)

from planning.robot.util_arm import get_arm_chain

def get_trajectory_manipulability(log_dir):
    """Fetches the exact continuous trajectory average to match the insertion kinematics plots."""
    pkl_path = os.path.join(log_dir, 'insertion_analysis.pkl')
    if not os.path.exists(pkl_path):
        return 0.0
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        
    x_common = np.linspace(0, 100, 101)
    interp_list = []
    
    for part, p_info in data.items():
        w_m = np.array(p_info['move_manipulability']) / (100**3)
        w_h = np.array(p_info['hold_manipulability']) / (100**3)
        x = np.linspace(0, 100, len(w_m))
        total_w = w_m + w_h
        interp_list.append(np.interp(x_common, x, total_w))
        
    if not interp_list: return 0.0
    return np.mean(np.mean(interp_list, axis=0))

def compute_jacobian(arm_chain, q, eps=1e-4):
    q = np.array(q, dtype=float)
    N = len(q)
    J = np.zeros((6, N))
    T0 = arm_chain.forward_kinematics(q)
    p0 = T0[:3, 3]
    R0 = T0[:3, :3]
    for i in range(N):
        q_plus = q.copy()
        q_plus[i] += eps
        T_plus = arm_chain.forward_kinematics(q_plus)
        p_plus = T_plus[:3, 3]
        R_plus = T_plus[:3, :3]
        J[:3, i] = (p_plus - p0) / eps/100
        skew_w_eps = (R_plus @ R0.T) - np.eye(3)
        J[3, i] = skew_w_eps[2, 1] / eps
        J[4, i] = skew_w_eps[0, 2] / eps
        J[5, i] = skew_w_eps[1, 0] / eps
    return J

def extract_raw_metrics(log_dir):
    tree_path = os.path.join(log_dir, 'tree_opt.pkl')
    preced_path = os.path.join(log_dir, 'precedence.pkl')
    grasps_path = os.path.join(log_dir, 'grasps.pkl')
    
    if not (os.path.exists(tree_path) and os.path.exists(preced_path) and os.path.exists(grasps_path)):
        return None
        
    with open(tree_path, 'rb') as f: tree = pickle.load(f)
    with open(preced_path, 'rb') as f: G_preced = pickle.load(f)
    with open(grasps_path, 'rb') as f: grasps_data = pickle.load(f)
        
    grasps = grasps_data['grasps']
    arm_type = grasps_data.get('arm', 'panda')
    arm_chains = {
        'right': get_arm_chain(arm_type, side='right'),
        'left': get_arm_chain(arm_type, side='left')
    }

    for part in grasps:
        grasps[part]['move'] = {grasp[0].grasp_id: grasp for grasp in grasps[part]['move']}
        grasps[part]['hold'] = {grasp.grasp_id: grasp for grasp in grasps[part]['hold']}

    root_node = [n for n in tree.nodes if tree.in_degree(n) == 0][0]
    
    raw_metrics = {
        'stable_holds': 0,
        'dynamic_travel_rad': 0.0,
        'static_distance_rad': 0.0,
        'cumulative_manipulability': 0.0,
        'role_swaps': 0,
        'grasp_switches': 0,
        'steps': 0
    }
    
    parent = root_node
    while tree.out_degree(parent) > 0:
        child = list(tree.successors(parent))[0]
        edge_data = tree.edges[parent, child]
        
        move_part, hold_part = edge_data['move_part'], edge_data['hold_part']
        
        assembled_parts = parent[0]
        G_preced_curr = G_preced.subgraph(assembled_parts)
        if nx.has_path(G_preced_curr, hold_part, move_part):
            if G_preced_curr.has_edge(hold_part, move_part):
                is_stable = True
            else:
                is_stable = True
                for base_part in G_preced_curr.predecessors(move_part):
                    if G_preced_curr.out_degree(base_part) == 1:
                        is_stable = False
                        break
        else:
            is_stable = False
            
        raw_metrics['stable_holds'] += int(is_stable)

        grasp_move_list = grasps[move_part]['move'][edge_data['move_grasp_id']]
        grasp_move, standoff_grasp = grasp_move_list[0], grasp_move_list[-1]
        grasp_hold = grasps[hold_part]['hold'][edge_data['hold_grasp_id']]
        
        curr_hold_side = grasp_hold.arm_key.split('_')[-1] if hasattr(grasp_hold, 'arm_key') else 'left'
        curr_move_side = grasp_move.arm_key.split('_')[-1] if hasattr(grasp_move, 'arm_key') else 'right'
        
        curr_hold_q = np.array(grasp_hold.arm_q)
        curr_move_q = np.array(grasp_move.arm_q)
        standoff_q = np.array(standoff_grasp.arm_q)
        insertion_travel = np.linalg.norm(curr_move_q - standoff_q)
        
        rest_q_hold = arm_chains[curr_hold_side].active_to_full(arm_chains[curr_hold_side].rest_q)
        rest_q_move = arm_chains[curr_move_side].active_to_full(arm_chains[curr_move_side].rest_q)
        
        prev_hold_part, prev_hold_grasp_id = parent[1], parent[2]
        if prev_hold_part is not None and prev_hold_grasp_id is not None:
            prev_hold_grasp = grasps[prev_hold_part]['hold'][prev_hold_grasp_id]
            prev_hold_side = prev_hold_grasp.arm_key.split('_')[-1] if hasattr(prev_hold_grasp, 'arm_key') else 'left'
            prev_hold_q = np.array(prev_hold_grasp.arm_q)
            
            is_role_switch = (curr_hold_side != prev_hold_side)
            if is_role_switch:
                raw_metrics['role_swaps'] += 1
                hold_travel = np.linalg.norm(curr_hold_q - rest_q_move)
                deliver_travel = np.linalg.norm(standoff_q - rest_q_move)
                fetch_travel = np.linalg.norm(prev_hold_q - rest_q_move)
            else:
                hold_travel = np.linalg.norm(curr_hold_q - prev_hold_q)
                deliver_travel = np.linalg.norm(standoff_q - rest_q_move)
                fetch_travel = 0.0
        else:
            is_role_switch = False
            hold_travel = 0.0
            deliver_travel = np.linalg.norm(standoff_q - rest_q_move)
            fetch_travel = 0.0
            
        dynamic_cost = hold_travel + deliver_travel + fetch_travel + insertion_travel
        static_cost = np.linalg.norm(curr_move_q - rest_q_move) + np.linalg.norm(curr_hold_q - rest_q_hold)
        
        if hold_travel > 0.01:
            raw_metrics['grasp_switches'] += 1

        J_m = compute_jacobian(arm_chains[curr_move_side], curr_move_q)
        w_m = np.sqrt(max(0, np.linalg.det(J_m @ J_m.T)))
        J_h = compute_jacobian(arm_chains[curr_hold_side], curr_hold_q)
        w_h = np.sqrt(max(0, np.linalg.det(J_h @ J_h.T)))
        
        raw_metrics['dynamic_travel_rad'] += dynamic_cost
        raw_metrics['static_distance_rad'] += static_cost
        raw_metrics['cumulative_manipulability'] += (w_m + w_h)
        raw_metrics['steps'] += 1
        
        parent = child
        
    if raw_metrics['steps'] > 0:
        raw_metrics['avg_manipulability'] = raw_metrics['cumulative_manipulability'] / raw_metrics['steps']
        raw_metrics['avg_manipulability'] = raw_metrics['avg_manipulability']
    else:
        raw_metrics['avg_manipulability'] = 0.0
        
    return raw_metrics

def extract_l1_metrics(log_dir):
    """Calculates the physical displacement (Manhattan Distance) independent of optimization L2 heuristics."""
    tree_path = os.path.join(log_dir, 'tree_opt.pkl')
    grasps_path = os.path.join(log_dir, 'grasps.pkl')
    
    if not (os.path.exists(tree_path) and os.path.exists(grasps_path)):
        return None
        
    with open(tree_path, 'rb') as f: tree = pickle.load(f)
    with open(grasps_path, 'rb') as f: grasps_data = pickle.load(f)
        
    grasps = grasps_data['grasps']
    arm_type = grasps_data.get('arm', 'panda')
    arm_chains = {
        'right': get_arm_chain(arm_type, side='right'),
        'left': get_arm_chain(arm_type, side='left')
    }

    for part in grasps:
        grasps[part]['move'] = {g[0].grasp_id: g for g in grasps[part]['move']}
        grasps[part]['hold'] = {g.grasp_id: g for g in grasps[part]['hold']}

    root_node = [n for n in tree.nodes if tree.in_degree(n) == 0][0]
    
    l1_dynamic = 0.0
    l1_static = 0.0
    steps = 0
    
    parent = root_node
    while tree.out_degree(parent) > 0:
        child = list(tree.successors(parent))[0]
        edge_data = tree.edges[parent, child]
        
        move_part, hold_part = edge_data['move_part'], edge_data['hold_part']
        
        grasp_move_list = grasps[move_part]['move'][edge_data['move_grasp_id']]
        grasp_move, standoff_grasp = grasp_move_list[0], grasp_move_list[-1]
        grasp_hold = grasps[hold_part]['hold'][edge_data['hold_grasp_id']]
        
        curr_hold_side = grasp_hold.arm_key.split('_')[-1] if hasattr(grasp_hold, 'arm_key') else 'left'
        curr_move_side = grasp_move.arm_key.split('_')[-1] if hasattr(grasp_move, 'arm_key') else 'right'
        
        curr_hold_q = np.array(grasp_hold.arm_q)
        curr_move_q = np.array(grasp_move.arm_q)
        standoff_q = np.array(standoff_grasp.arm_q)
        insertion_travel = np.linalg.norm(curr_move_q - standoff_q, ord=1)
        
        rest_q_hold = arm_chains[curr_hold_side].active_to_full(arm_chains[curr_hold_side].rest_q)
        rest_q_move = arm_chains[curr_move_side].active_to_full(arm_chains[curr_move_side].rest_q)
        
        prev_hold_part, prev_hold_grasp_id = parent[1], parent[2]
        if prev_hold_part is not None and prev_hold_grasp_id is not None:
            prev_hold_grasp = grasps[prev_hold_part]['hold'][prev_hold_grasp_id]
            prev_hold_side = prev_hold_grasp.arm_key.split('_')[-1] if hasattr(prev_hold_grasp, 'arm_key') else 'left'
            prev_hold_q = np.array(prev_hold_grasp.arm_q)
            
            is_role_switch = (curr_hold_side != prev_hold_side)
            if is_role_switch:
                hold_travel = np.linalg.norm(curr_hold_q - rest_q_move, ord=1)
                deliver_travel = np.linalg.norm(standoff_q - rest_q_move, ord=1)
                fetch_travel = np.linalg.norm(prev_hold_q - rest_q_move, ord=1)
            else:
                hold_travel = np.linalg.norm(curr_hold_q - prev_hold_q, ord=1)
                deliver_travel = np.linalg.norm(standoff_q - rest_q_move, ord=1)
                fetch_travel = 0.0
        else:
            hold_travel = 0.0
            deliver_travel = np.linalg.norm(standoff_q - rest_q_move, ord=1)
            fetch_travel = 0.0
            
        l1_dynamic += (hold_travel + deliver_travel + fetch_travel + insertion_travel)
        l1_static += (np.linalg.norm(curr_move_q - rest_q_move, ord=1) + np.linalg.norm(curr_hold_q - rest_q_hold, ord=1))
        steps += 1
        
        parent = child
        
    return {'l1_dynamic': l1_dynamic, 'l1_static': l1_static, 'steps': steps}

def main(test_name):
    base_dir = os.path.join('logs', test_name)
    if not os.path.exists(base_dir):
        print(f"Directory {base_dir} not found.")
        return
        
    assemblies = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    print(assemblies)
    
    rows_l2 = []
    rows_l1 = []
    
    print("\n" + "="*50)
    print(f"{'ASSEMBLY':<25} | {'STABLE HOLDS (Orig / New)'}")
    print("-" * 50)
    
    for assembly in sorted(assemblies):
        orig_dir = os.path.join(base_dir, assembly, 'original')
        new_dir = os.path.join(base_dir, assembly, 'new')
        
        orig = extract_raw_metrics(orig_dir)
        new = extract_raw_metrics(new_dir)
        orig_l1 = extract_l1_metrics(orig_dir)
        new_l1 = extract_l1_metrics(new_dir)
        
        if orig and new and orig_l1 and new_l1:
            
            # --- NEW OVERRIDE: Sync metrics with insertion trajectory averages ---
            traj_orig = get_trajectory_manipulability(orig_dir)
            traj_new = get_trajectory_manipulability(new_dir)
            
            if traj_orig > 0: orig['avg_manipulability'] = traj_orig
            if traj_new > 0: new['avg_manipulability'] = traj_new
            # -------------------------------------------------------------------

            print(f"{assembly.replace('_', ' ').title():<25} | {orig['stable_holds']} / {new['stable_holds']}")
            
            # --- 1. L2 Optimization Heuristics Table Data ---
            rows_l2.append({
                'Assembly': assembly.replace('_', ' ').title(),
                'Dynamic Travel (rad) (Orig / New)': f"{round(orig['dynamic_travel_rad'], 2)} / {round(new['dynamic_travel_rad'], 2)}",
                'Static Distance (rad) (Orig / New)': f"{round(orig['static_distance_rad'], 2)} / {round(new['static_distance_rad'], 2)}",
                'Avg Manipulability w (Orig / New)': f"{round(orig['avg_manipulability'], 3)} / {round(new['avg_manipulability'], 3)}",
                'Role Swaps (Orig / New)': f"{orig['role_swaps']} / {new['role_swaps']}",
                'Grasp Switches (Orig / New)': f"{orig['grasp_switches']} / {new['grasp_switches']}"
            })
            
            # --- 2. L1 Physical Displacement Table Data ---
            orig_avg_dyn = orig_l1['l1_dynamic'] / orig_l1['steps'] if orig_l1['steps'] > 0 else 0.0
            new_avg_dyn = new_l1['l1_dynamic'] / new_l1['steps'] if new_l1['steps'] > 0 else 0.0
            orig_avg_stat = orig_l1['l1_static'] / orig_l1['steps'] if orig_l1['steps'] > 0 else 0.0
            new_avg_stat = new_l1['l1_static'] / new_l1['steps'] if new_l1['steps'] > 0 else 0.0
            
            rows_l1.append({
                'Assembly': assembly.replace('_', ' ').title(),
                'Total L1 Dyn. Travel (Orig / New)': f"{round(orig_l1['l1_dynamic'], 2)} / {round(new_l1['l1_dynamic'], 2)}",
                'Avg L1 Dyn. per Part (Orig / New)': f"{round(orig_avg_dyn, 2)} / {round(new_avg_dyn, 2)}",
                'Total L1 Stat. Dist. (Orig / New)': f"{round(orig_l1['l1_static'], 2)} / {round(new_l1['l1_static'], 2)}",
                'Avg L1 Stat. per Part (Orig / New)': f"{round(orig_avg_stat, 2)} / {round(new_avg_stat, 2)}"
            })

    print("="*50 + "\n")

    if not rows_l2:
        print("No valid optimization trees found.")
        return

    results_dir = os.path.join('results', test_name, 'csv_reports')
    os.makedirs(results_dir, exist_ok=True)
    
    # --- EXPORT L2 HEURISTICS ---
    out_path_l2 = os.path.join(results_dir, 'raw_optimization_metrics.csv')
    pd.DataFrame(rows_l2).to_csv(out_path_l2, index=False)
    print(f"Successfully exported raw weight-agnostic L2 metrics to {out_path_l2}")
    
    df_l2 = pd.DataFrame(rows_l2)
    df_l2.columns = ['Assembly', 'Dyn. Travel (rad)', 'Stat. Dist. (rad)', 'Avg. Manip. (w)', 'Role Swaps', 'Grasp Switches']
    latex_path_l2 = os.path.join(results_dir, 'raw_optimization_metrics.tex')
    df_l2.to_latex(latex_path_l2, index=False, column_format='lccccc')
    print(f"Successfully exported L2 LaTeX table to {latex_path_l2}")
    
    # --- EXPORT L1 DISPLACEMENT ---
    out_path_l1 = os.path.join(results_dir, 'physical_joint_displacement.csv')
    pd.DataFrame(rows_l1).to_csv(out_path_l1, index=False)
    print(f"Successfully exported physical L1 displacement metrics to {out_path_l1}")
    
    df_l1 = pd.DataFrame(rows_l1)
    df_l1.columns = ['Assembly', 'Total L1 Dyn.', 'Avg L1 Dyn./Part', 'Total L1 Stat.', 'Avg L1 Stat./Part']
    latex_path_l1 = os.path.join(results_dir, 'physical_joint_displacement.tex')
    df_l1.to_latex(latex_path_l1, index=False, column_format='lcccc')
    print(f"Successfully exported L1 LaTeX table to {latex_path_l1}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('test_name', type=str, help='Name of the test directory')
    args = parser.parse_args()
    main(args.test_name)