import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from scipy.spatial.transform import Rotation as R

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
sys.path.append(project_base_dir)

from planning.robot.util_arm import get_arm_chain

fontsize_legend = 18
fontsize_axis_label = 14
fontsize_axis_ticks = 16
fontsize_bar_label = 14

def get_kinematic_travel(log_dir):
    """Analytically extracts theoretical Dynamic and Static joint travel directly from the sequence tree."""
    tree_path = os.path.join(log_dir, 'tree_opt.pkl')
    grasps_path = os.path.join(log_dir, 'grasps.pkl')
    
    if not (os.path.exists(tree_path) and os.path.exists(grasps_path)):
        return None, None
        
    with open(tree_path, 'rb') as f: tree = pickle.load(f)
    with open(grasps_path, 'rb') as f: grasps_data = pickle.load(f)
        
    grasps = grasps_data['grasps'] if 'grasps' in grasps_data else grasps_data
    arm_type = grasps_data.get('arm', 'panda') if isinstance(grasps_data, dict) else 'panda'
    
    arm_chains = {
        'right': get_arm_chain(arm_type, side='right'),
        'left': get_arm_chain(arm_type, side='left')
    }

    for part in grasps:
        if isinstance(grasps[part]['move'], list):
            grasps[part]['move'] = {g[0].grasp_id: g for g in grasps[part]['move']}
        if isinstance(grasps[part]['hold'], list):
            grasps[part]['hold'] = {g.grasp_id: g for g in grasps[part]['hold']}

    try:
        root_node = [n for n in tree.nodes if tree.in_degree(n) == 0][0]
        dyn_travel = 0.0
        stat_dist = 0.0
        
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
                    hold_travel = np.linalg.norm(curr_hold_q - rest_q_move)
                    deliver_travel = np.linalg.norm(standoff_q - rest_q_move)
                    fetch_travel = np.linalg.norm(prev_hold_q - rest_q_move)
                else:
                    hold_travel = np.linalg.norm(curr_hold_q - prev_hold_q)
                    deliver_travel = np.linalg.norm(standoff_q - rest_q_move)
                    fetch_travel = 0.0
            else:
                hold_travel = 0.0
                deliver_travel = np.linalg.norm(standoff_q - rest_q_move)
                fetch_travel = 0.0
                
            dyn_travel += (hold_travel + deliver_travel + fetch_travel + insertion_travel)
            stat_dist += (np.linalg.norm(curr_move_q - rest_q_move) + np.linalg.norm(curr_hold_q - rest_q_hold))
            
            parent = child
            
        return dyn_travel, stat_dist
    except Exception as e:
        print(f"Kinematic Travel Error for {log_dir}: {e}")
        return None, None

def get_l1_kinematic_travel(log_dir):
    """Analytically extracts exact L1 Physical Displacement and step counts."""
    tree_path = os.path.join(log_dir, 'tree_opt.pkl')
    grasps_path = os.path.join(log_dir, 'grasps.pkl')
    
    if not (os.path.exists(tree_path) and os.path.exists(grasps_path)):
        return None, None, 0
        
    with open(tree_path, 'rb') as f: tree = pickle.load(f)
    with open(grasps_path, 'rb') as f: grasps_data = pickle.load(f)
        
    grasps = grasps_data['grasps'] if 'grasps' in grasps_data else grasps_data
    arm_type = grasps_data.get('arm', 'panda') if isinstance(grasps_data, dict) else 'panda'
    
    arm_chains = {
        'right': get_arm_chain(arm_type, side='right'),
        'left': get_arm_chain(arm_type, side='left')
    }

    for part in grasps:
        if isinstance(grasps[part]['move'], list):
            grasps[part]['move'] = {g[0].grasp_id: g for g in grasps[part]['move']}
        if isinstance(grasps[part]['hold'], list):
            grasps[part]['hold'] = {g.grasp_id: g for g in grasps[part]['hold']}

    try:
        root_node = [n for n in tree.nodes if tree.in_degree(n) == 0][0]
        l1_dyn = 0.0
        l1_stat = 0.0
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
                
            l1_dyn += (hold_travel + deliver_travel + fetch_travel + insertion_travel)
            l1_stat += (np.linalg.norm(curr_move_q - rest_q_move, ord=1) + np.linalg.norm(curr_hold_q - rest_q_hold, ord=1))
            steps += 1
            
            parent = child
            
        return l1_dyn, l1_stat, steps
    except Exception as e:
        print(f"L1 Travel Error for {log_dir}: {e}")
        return None, None, 0

def get_raw_move_score(G_preced, m_part, m_grasp):
    part_pts = []
    for pred in G_preced.predecessors(m_part):
        part_pts.extend(G_preced.edges[pred, m_part]['contact_points'])
    if len(part_pts) == 0: return 0.0
    part_pts = np.array(part_pts)
    grasp_pts = np.array(m_grasp.contact_points)
    part_com = G_preced.nodes[m_part]['com']
    path = G_preced.nodes[m_part]['path']
    contact_dir = path[-1][:3] - path[0][:3]
    contact_dir /= np.linalg.norm(contact_dir)
    p_torque = np.sum(np.cross(part_pts - part_com, contact_dir / len(part_pts)), axis=0)
    g_torque = np.sum(np.cross(grasp_pts - part_com, -contact_dir / len(grasp_pts)), axis=0)
    return np.linalg.norm(p_torque + g_torque) / len(grasp_pts)

def get_raw_hold_score(h_grasp, m_grasp):
    angle_diff = (R.from_quat(h_grasp.quat[[1, 2, 3, 0]]).inv() * R.from_quat(m_grasp.quat[[1, 2, 3, 0]])).magnitude()
    return angle_diff * len(h_grasp.contact_points)

def get_move_hold_scores(log_dir):
    tree_path = os.path.join(log_dir, 'tree_opt.pkl')
    grasps_path = os.path.join(log_dir, 'grasps.pkl')
    preced_path = os.path.join(log_dir, 'precedence.pkl')
    if not (os.path.exists(tree_path) and os.path.exists(grasps_path) and os.path.exists(preced_path)):
        return None, None, None, None
    with open(tree_path, 'rb') as f: tree = pickle.load(f)
    with open(grasps_path, 'rb') as f: grasps = pickle.load(f)
    with open(preced_path, 'rb') as f: G_preced = pickle.load(f)

    if 'grasps' in grasps and isinstance(grasps['grasps'], dict):
        g_dict = grasps['grasps']
        for part in g_dict:
            if isinstance(g_dict[part]['move'], list):
                g_dict[part]['move'] = {g[0].grasp_id: g for g in g_dict[part]['move']}
            if isinstance(g_dict[part]['hold'], list):
                g_dict[part]['hold'] = {g.grasp_id: g for g in g_dict[part]['hold']}
    else:
        g_dict = grasps

    max_m, max_h = 1e-6, 1e-6
    for part in g_dict:
        if G_preced.nodes[part].get('path') is not None:
            for g_id, g_list in g_dict[part]['move'].items():
                score = get_raw_move_score(G_preced, part, g_list[0])
                if score > max_m: max_m = score
        for g_id, h_grasp in g_dict[part]['hold'].items():
            theo_max = np.pi * len(h_grasp.contact_points)
            if theo_max > max_h: max_h = theo_max

    sum_move_raw, sum_hold_raw = 0.0, 0.0
    sum_move_norm, sum_hold_norm = 0.0, 0.0
    num_steps = 0  
    try:
        root_node = [n for n in tree.nodes if tree.in_degree(n) == 0][0]
        curr_node = root_node
        while tree.out_degree(curr_node) > 0:
            child_node = list(tree.successors(curr_node))[0]
            edge = tree.edges[curr_node, child_node]
            m_part, h_part = edge['move_part'], edge['hold_part']
            m_grasp_id, h_grasp_id = edge['move_grasp_id'], edge['hold_grasp_id']
            m_grasp = g_dict[m_part]['move'][m_grasp_id][0]
            h_grasp = g_dict[h_part]['hold'][h_grasp_id]
            r_move = get_raw_move_score(G_preced, m_part, m_grasp)
            r_hold = get_raw_hold_score(h_grasp, m_grasp)
            sum_move_raw += r_move
            sum_hold_raw += r_hold
            sum_move_norm += r_move / max_m
            sum_hold_norm += r_hold / max_h
            curr_node = child_node
            num_steps += 1
        if num_steps > 0:
            sum_move_norm /= num_steps
            sum_hold_norm /= num_steps
    except Exception:
        return None, None, None, None
    return sum_move_raw, sum_hold_raw, sum_move_norm, sum_hold_norm

def extract_manipulability(log_dir):
    analysis_path = os.path.join(log_dir, 'insertion_analysis.pkl')
    if not os.path.exists(analysis_path): return None
    with open(analysis_path, 'rb') as f: data = pickle.load(f)
    x_common = np.linspace(0, 100, 101)
    interp_curves = []
    for part, p_data in data.items():
        w_move = p_data['move_manipulability']
        w_hold = p_data['hold_manipulability']
        if len(w_move) == 0: continue
        x_orig = np.linspace(0, 100, len(w_move))
        total_w = np.array(w_move) + np.array(w_hold)
        total_w /= (100**3)  
        interp_curves.append(np.interp(x_common, x_orig, total_w))
    if len(interp_curves) == 0: return None
    return np.mean(interp_curves, axis=0)

def main():
    print("\n" + "="*55)
    print("   DYNAMIC ABLATION STUDY GENERATOR (FINAL)")
    print("="*55)
    
    study_name = input("Enter a name for this Ablation Study (e.g., 'distance_weights'): ").strip()
    if not study_name: study_name = "ablation_study"
        
    output_dir = os.path.join('results', 'ablation_studies', study_name)
    os.makedirs(output_dir, exist_ok=True)
    
    experiments = []
    print("\n[INPUT INSTRUCTIONS]")
    print("1. The FIRST experiment you enter MUST contain the 'original' baseline logs.")
    print("2. For subsequent experiments, only the 'new' folders will be evaluated.")
    print("3. Leave the Folder Name blank and press Enter to finish inputting.\n")
    
    while True:
        folder = input(f"Experiment {len(experiments)+1} Folder Name (inside 'logs/'): ").strip()
        if not folder:
            if len(experiments) == 0:
                print("Error: You must enter at least one experiment.")
                continue
            break
        label = input(f"Enter Legend Label for '{folder}' (e.g., 'Baseline Weights'): ").strip()
        if not label: label = folder
        experiments.append({'folder': folder, 'label': label})

    base_exp = experiments[0]['folder']
    base_dir = os.path.join('logs', base_exp)
    if not os.path.exists(base_dir):
        print(f"\nError: Base experiment '{base_dir}' not found. Exiting.")
        return

    assemblies = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    
    joint_rows, score_rows = [], []
    plot_data_kinematics = {asm: {} for asm in assemblies}
    plot_data_scores = {asm: {} for asm in assemblies}
    plot_data_travel = {asm: {} for asm in assemblies}
    
    # New L1 data containers
    plot_data_l1_total = {asm: {} for asm in assemblies}
    plot_data_l1_avg = {asm: {} for asm in assemblies}

    print(f"\nAnalyzing logs and evaluating {len(assemblies)} assemblies...")
    
    for asm in assemblies:
        orig_dir = os.path.join('logs', base_exp, asm, 'original')
        orig_dyn, orig_stat = get_kinematic_travel(orig_dir)
        orig_l1_dyn, orig_l1_stat, orig_steps = get_l1_kinematic_travel(orig_dir)
        orig_m_raw, orig_h_raw, orig_m_norm, orig_h_norm = get_move_hold_scores(orig_dir)
        
        plot_data_kinematics[asm]['Original'] = extract_manipulability(orig_dir)
        if orig_m_norm is not None:
            plot_data_scores[asm]['Original'] = {'move': orig_m_norm, 'hold': orig_h_norm}
        if orig_dyn is not None and orig_stat is not None:
            plot_data_travel[asm]['Original'] = {'dyn': orig_dyn, 'stat': orig_stat}
        if orig_l1_dyn is not None and orig_l1_stat is not None:
            plot_data_l1_total[asm]['Original'] = {'dyn': orig_l1_dyn, 'stat': orig_l1_stat}
            orig_avg_d = orig_l1_dyn / orig_steps if orig_steps > 0 else 0.0
            orig_avg_s = orig_l1_stat / orig_steps if orig_steps > 0 else 0.0
            plot_data_l1_avg[asm]['Original'] = {'dyn': orig_avg_d, 'stat': orig_avg_s}

        j_row = {'Assembly': asm.upper()}
        s_row = {'Assembly': asm.upper()}
        j_row['Orig (Dyn / Stat)'] = f"{orig_dyn:.2f} / {orig_stat:.2f}" if orig_dyn else "N/A"
        s_row['Orig Norm (Move / Hold)'] = f"{orig_m_norm:.3f} / {orig_h_norm:.2f}" if orig_m_norm else "N/A"

        for exp in experiments:
            new_dir = os.path.join('logs', exp['folder'], asm, 'new')
            new_dyn, new_stat = get_kinematic_travel(new_dir)
            new_l1_dyn, new_l1_stat, new_steps = get_l1_kinematic_travel(new_dir)
            new_m_raw, new_h_raw, new_m_norm, new_h_norm = get_move_hold_scores(new_dir)
            
            lbl = exp['label']
            plot_data_kinematics[asm][lbl] = extract_manipulability(new_dir)
            if new_m_norm is not None:
                plot_data_scores[asm][lbl] = {'move': new_m_norm, 'hold': new_h_norm}
            if new_dyn is not None and new_stat is not None:
                plot_data_travel[asm][lbl] = {'dyn': new_dyn, 'stat': new_stat}
            if new_l1_dyn is not None and new_l1_stat is not None:
                plot_data_l1_total[asm][lbl] = {'dyn': new_l1_dyn, 'stat': new_l1_stat}
                new_avg_d = new_l1_dyn / new_steps if new_steps > 0 else 0.0
                new_avg_s = new_l1_stat / new_steps if new_steps > 0 else 0.0
                plot_data_l1_avg[asm][lbl] = {'dyn': new_avg_d, 'stat': new_avg_s}
            
            j_row[f"{lbl} Diff (Dyn / Stat)"] = f"{(new_dyn - orig_dyn):+.2f} / {(new_stat - orig_stat):+.2f}" if new_dyn and orig_dyn else "N/A"
            s_row[f"{lbl} Diff Norm (Move / Hold)"] = f"{(new_m_norm - orig_m_norm):+.3f} / {(new_h_norm - orig_h_norm):+.2f}" if new_m_norm and orig_m_norm else "N/A"
            
        joint_rows.append(j_row)
        score_rows.append(s_row)

    pd.DataFrame(joint_rows).to_csv(os.path.join(output_dir, 'ablation_joint_differences.csv'), index=False)
    pd.DataFrame(score_rows).to_csv(os.path.join(output_dir, 'ablation_score_differences.csv'), index=False)

    color_map = ['#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

    # --- PLOT 1: KINEMATICS ---
    valid_assemblies = [asm for asm in assemblies if plot_data_kinematics[asm].get('Original') is not None]
    n = len(valid_assemblies)
    cols = min(3, n)
    rows = math.ceil(n / cols) if n > 0 else 1
    
    fig_kin, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
    axes = axes.flatten()
    x_common = np.linspace(0, 100, 101)

    for i, asm in enumerate(valid_assemblies):
        ax = axes[i]
        ax.plot(x_common, plot_data_kinematics[asm]['Original'], color='#1f77b4', linestyle='--', linewidth=2.5, alpha=0.8, label='Fabrica')
        for j, exp in enumerate(experiments):
            lbl = exp['label']
            if plot_data_kinematics[asm].get(lbl) is not None:
                ax.plot(x_common, plot_data_kinematics[asm][lbl], color=color_map[j % len(color_map)], linestyle='-', linewidth=3.0, label=lbl)
        ax.set_title(asm.replace('_', ' ').title(), fontsize=fontsize_legend, fontweight='bold')
        ax.set_xlabel("Extraction Progress (%)", fontsize=fontsize_axis_label)
        ax.set_ylabel("Avg Total Manipulability ($w_{move} + w_{hold}$)", fontsize=fontsize_axis_label)
        ax.tick_params(axis='both', labelsize=fontsize_axis_ticks)
        ax.grid(True, alpha=0.4)

        
    for i in range(len(valid_assemblies), len(axes)): axes[i].set_visible(False)
    
    #fig_kin.suptitle(f"Ablation Study Kinematics: {study_name.replace('_', ' ').title()}", fontsize=20, fontweight='bold')
    plt.tight_layout()
    fig_kin.subplots_adjust(top=0.92 if rows > 1 else 0.85)

    empty_spots = (cols * rows) - n
    if empty_spots > 0 and cols >= 2:
        col0_x0 = axes[0].get_position().x0
        col1_x0 = axes[1].get_position().x0
        col_width = col1_x0 - col0_x0
        shift = (empty_spots * col_width) / 2.0
        last_row_count = cols - empty_spots
        for i in range(n - last_row_count, n):
            ax = axes[i]
            pos = ax.get_position()
            pos.x0 += shift
            pos.x1 += shift
            ax.set_position(pos)

    # 1. Standard layout FIRST
    plt.tight_layout()
    # Explicitly lock wspace so tight_layout doesn't squish the plots horizontally
    fig_kin.subplots_adjust(top=0.90 if rows > 1 else 0.85, wspace=0.35, hspace=0.35)

    # 2. Add the figure legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig_kin.legend(handles, labels, loc='upper center', 
                   bbox_to_anchor=(0.5, 0.98), 
                   ncol=len(experiments) + 1, 
                   fontsize=fontsize_legend)

    # 3. Safely center the bottom row using bounds (avoids Bbox width corruption)
    empty_spots = (cols * rows) - n
    if empty_spots > 0 and cols >= 2:
        col0_x0 = axes[0].get_position().x0
        col1_x0 = axes[1].get_position().x0
        col_width = col1_x0 - col0_x0
        shift = (empty_spots * col_width) / 2.0
        
        last_row_count = cols - empty_spots
        for i in range(n - last_row_count, n):
            ax = axes[i]
            # Safely extract and re-apply bounds to maintain the correct width
            x0, y0, width, height = ax.get_position().bounds
            ax.set_position([x0 + shift, y0, width, height])

    fig_kin.savefig(os.path.join(output_dir, 'global_ablation_kinematics.png'), dpi=300)
    plt.close(fig_kin)

    # --- PLOT 2: NORMALIZED MOVE & HOLD SCORES ---
    valid_score_assemblies = [asm for asm in valid_assemblies if 'Original' in plot_data_scores[asm]]
    if valid_score_assemblies:
        fig_bar, (ax_move, ax_hold) = plt.subplots(2, 1, figsize=(max(10, n * 2.8), 11))
        bar_width = 0.8 / (len(experiments) + 1)
        x_indices = np.arange(len(valid_score_assemblies))
        
        move_orig = [plot_data_scores[asm]['Original']['move'] for asm in valid_score_assemblies]
        hold_orig = [plot_data_scores[asm]['Original']['hold'] for asm in valid_score_assemblies]
        
        r_m_orig = ax_move.bar(x_indices, move_orig, width=bar_width, label='Fabrica', color='#1f77b4', edgecolor='black', alpha=0.8)
        r_h_orig = ax_hold.bar(x_indices, hold_orig, width=bar_width, label='Fabrica', color='#1f77b4', edgecolor='black', alpha=0.8)
        ax_move.bar_label(r_m_orig, fmt='%.2f', padding=3, fontsize=fontsize_bar_label)
        ax_hold.bar_label(r_h_orig, fmt='%.2f', padding=3, fontsize=fontsize_bar_label)
        
        for j, exp in enumerate(experiments):
            lbl = exp['label']
            color = color_map[j % len(color_map)]
            offset = (j + 1) * bar_width
            m_exp = [plot_data_scores[asm].get(lbl, {}).get('move', 0.0) for asm in valid_score_assemblies]
            h_exp = [plot_data_scores[asm].get(lbl, {}).get('hold', 0.0) for asm in valid_score_assemblies]
            r_m_exp = ax_move.bar(x_indices + offset, m_exp, width=bar_width, label=lbl, color=color, edgecolor='black')
            r_h_exp = ax_hold.bar(x_indices + offset, h_exp, width=bar_width, label=lbl, color=color, edgecolor='black')
            ax_move.bar_label(r_m_exp, fmt='%.2f', padding=3, fontsize=fontsize_bar_label)
            ax_hold.bar_label(r_h_exp, fmt='%.2f', padding=3, fontsize=fontsize_bar_label)

        ax_move.set_title("Normalized Move Score", fontsize=fontsize_legend, fontweight='bold')
        ax_move.set_xticks(x_indices + (bar_width * len(experiments) / 2))
        ax_move.set_xticklabels([a.replace('_', ' ').title() for a in valid_score_assemblies], fontsize=fontsize_axis_ticks)
        ax_move.set_ylabel("Normalized Score (0-1)", fontsize=fontsize_axis_label)
        ax_move.set_ylim([0, max(max(move_orig), 0.3) * 1.25])
        ax_move.grid(axis='y', alpha=0.4, linestyle='--')
        ax_move.tick_params(axis='both', labelsize=fontsize_axis_ticks)

        ax_hold.set_title("Normalized Hold Score", fontsize=fontsize_legend, fontweight='bold')
        ax_hold.set_xticks(x_indices + (bar_width * len(experiments) / 2))
        ax_hold.set_xticklabels([a.replace('_', ' ').title() for a in valid_score_assemblies], fontsize=fontsize_axis_ticks)
        ax_hold.set_ylabel("Normalized Score (0-1)", fontsize=fontsize_axis_label)
        ax_hold.set_ylim([0, max(max(hold_orig), 0.6) * 1.25])
        ax_hold.grid(axis='y', alpha=0.4, linestyle='--')
        ax_hold.tick_params(axis='both', labelsize=fontsize_axis_ticks)

        # Grab handles from the top axis
        handles, labels = ax_move.get_legend_handles_labels()
        
        # Place it at the top center of the figure
        fig_bar.legend(handles, labels, loc='upper center', 
                       bbox_to_anchor=(0.5, 1.0), 
                       ncol=len(experiments) + 1, 
                       fontsize=fontsize_legend)

        # Tell tight_layout to leave the top 5% of the figure empty for the legend
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        
        fig_bar.savefig(os.path.join(output_dir, 'global_ablation_normalized_scores.png'), dpi=300)
        plt.close(fig_bar)

    # --- PLOT 3: L2 DYNAMIC & STATIC TRAVEL SCORES (Heuristics) ---
    valid_travel_assemblies = [asm for asm in valid_assemblies if 'Original' in plot_data_travel[asm]]
    if valid_travel_assemblies:
        fig_travel, (ax_dyn, ax_stat) = plt.subplots(2, 1, figsize=(max(10, n * 2.8), 11))
        bar_width = 0.8 / (len(experiments) + 1)
        x_indices = np.arange(len(valid_travel_assemblies))
        
        dyn_orig = [plot_data_travel[asm]['Original']['dyn'] for asm in valid_travel_assemblies]
        stat_orig = [plot_data_travel[asm]['Original']['stat'] for asm in valid_travel_assemblies]
        
        r_d_orig = ax_dyn.bar(x_indices, dyn_orig, width=bar_width, label='Fabrica', color='#1f77b4', edgecolor='black', alpha=0.8)
        r_s_orig = ax_stat.bar(x_indices, stat_orig, width=bar_width, label='Fabrica', color='#1f77b4', edgecolor='black', alpha=0.8)
        ax_dyn.bar_label(r_d_orig, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)
        ax_stat.bar_label(r_s_orig, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)

        for j, exp in enumerate(experiments):
            lbl = exp['label']
            color = color_map[j % len(color_map)]
            offset = (j + 1) * bar_width
            d_exp = [plot_data_travel[asm].get(lbl, {}).get('dyn', 0.0) for asm in valid_travel_assemblies]
            s_exp = [plot_data_travel[asm].get(lbl, {}).get('stat', 0.0) for asm in valid_travel_assemblies]
            r_d_exp = ax_dyn.bar(x_indices + offset, d_exp, width=bar_width, label=lbl, color=color, edgecolor='black')
            r_s_exp = ax_stat.bar(x_indices + offset, s_exp, width=bar_width, label=lbl, color=color, edgecolor='black')
            ax_dyn.bar_label(r_d_exp, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)
            ax_stat.bar_label(r_s_exp, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)

        ax_dyn.set_title("L2 Dynamic Travel", fontsize=fontsize_legend, fontweight='bold')
        ax_dyn.set_xticks(x_indices + (bar_width * len(experiments) / 2))
        ax_dyn.set_xticklabels([a.replace('_', ' ').title() for a in valid_travel_assemblies], fontsize=fontsize_axis_ticks)
        ax_dyn.set_ylabel("Travel Distance (rad)", fontsize=fontsize_axis_label)
        ax_dyn.set_ylim([0, max(max(dyn_orig), 5.0) * 1.25])
        ax_dyn.grid(axis='y', alpha=0.4, linestyle='--')
        ax_dyn.tick_params(axis='both', labelsize=fontsize_axis_ticks)

        ax_stat.set_title("L2 Static Distance", fontsize=fontsize_legend, fontweight='bold')
        ax_stat.set_xticks(x_indices + (bar_width * len(experiments) / 2))
        ax_stat.set_xticklabels([a.replace('_', ' ').title() for a in valid_travel_assemblies], fontsize=fontsize_axis_ticks)
        ax_stat.set_ylabel("Static Distance (rad)", fontsize=fontsize_axis_label)
        ax_stat.set_ylim([0, max(max(stat_orig), 5.0) * 1.25])
        ax_stat.grid(axis='y', alpha=0.4, linestyle='--')
        ax_stat.tick_params(axis='both', labelsize=fontsize_axis_ticks)

        # Grab handles from the top axis
        handles, labels = ax_dyn.get_legend_handles_labels()
        
        # Place it at the top center of the figure
        fig_travel.legend(handles, labels, loc='upper center', 
                       bbox_to_anchor=(0.5, 1.0), 
                       ncol=len(experiments) + 1, 
                       fontsize=fontsize_legend)

        # Tell tight_layout to leave the top 5% of the figure empty for the legend
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        
        fig_travel.savefig(os.path.join(output_dir, 'global_ablation_travel_scores.png'), dpi=300)
        plt.close(fig_travel)
        
    # --- PLOT 4: L1 TOTAL DYNAMIC & STATIC TRAVEL SCORES (Physical Displacement) ---
    valid_l1_assemblies = [asm for asm in valid_assemblies if 'Original' in plot_data_l1_total[asm]]
    if valid_l1_assemblies:
        fig_l1_total, (ax_l1_dyn, ax_l1_stat) = plt.subplots(2, 1, figsize=(max(10, n * 2.8), 11))
        bar_width = 0.8 / (len(experiments) + 1)
        x_indices = np.arange(len(valid_l1_assemblies))
        
        l1_dyn_orig = [plot_data_l1_total[asm]['Original']['dyn'] for asm in valid_l1_assemblies]
        l1_stat_orig = [plot_data_l1_total[asm]['Original']['stat'] for asm in valid_l1_assemblies]
        
        r_l1_d_orig = ax_l1_dyn.bar(x_indices, l1_dyn_orig, width=bar_width, label='Fabrica', color='#1f77b4', edgecolor='black', alpha=0.8)
        r_l1_s_orig = ax_l1_stat.bar(x_indices, l1_stat_orig, width=bar_width, label='Fabrica', color='#1f77b4', edgecolor='black', alpha=0.8)
        ax_l1_dyn.bar_label(r_l1_d_orig, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)
        ax_l1_stat.bar_label(r_l1_s_orig, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)
        
        for j, exp in enumerate(experiments):
            lbl = exp['label']
            color = color_map[j % len(color_map)]
            offset = (j + 1) * bar_width
            l1_d_exp = [plot_data_l1_total[asm].get(lbl, {}).get('dyn', 0.0) for asm in valid_l1_assemblies]
            l1_s_exp = [plot_data_l1_total[asm].get(lbl, {}).get('stat', 0.0) for asm in valid_l1_assemblies]
            
            r_l1_d_exp = ax_l1_dyn.bar(x_indices + offset, l1_d_exp, width=bar_width, label=lbl, color=color, edgecolor='black')
            r_l1_s_exp = ax_l1_stat.bar(x_indices + offset, l1_s_exp, width=bar_width, label=lbl, color=color, edgecolor='black')
            ax_l1_dyn.bar_label(r_l1_d_exp, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)
            ax_l1_stat.bar_label(r_l1_s_exp, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)

        ax_l1_dyn.set_title("Total L1 Dynamic Travel Distance", fontsize=fontsize_legend, fontweight='bold')
        ax_l1_dyn.set_xticks(x_indices + (bar_width * len(experiments) / 2))
        ax_l1_dyn.set_xticklabels([a.replace('_', ' ').title() for a in valid_l1_assemblies], fontsize=fontsize_axis_ticks)
        ax_l1_dyn.set_ylabel("Total Angle Displacement (rad)", fontsize=fontsize_axis_label)
        ax_l1_dyn.set_ylim([0, max(max(l1_dyn_orig), 5.0) * 1.25])
        ax_l1_dyn.grid(axis='y', alpha=0.4, linestyle='--')
        ax_l1_dyn.tick_params(axis='both', labelsize=fontsize_axis_ticks)

        ax_l1_stat.set_title("Total L1 Static Posture Distance", fontsize=fontsize_legend, fontweight='bold')
        ax_l1_stat.set_xticks(x_indices + (bar_width * len(experiments) / 2))
        ax_l1_stat.set_xticklabels([a.replace('_', ' ').title() for a in valid_l1_assemblies], fontsize=fontsize_axis_ticks)
        ax_l1_stat.set_ylabel("Total Angle Displacement (rad)", fontsize=fontsize_axis_label)
        ax_l1_stat.set_ylim([0, max(max(l1_stat_orig), 5.0) * 1.25])
        ax_l1_stat.grid(axis='y', alpha=0.4, linestyle='--')
        ax_l1_stat.tick_params(axis='both', labelsize=fontsize_axis_ticks)

        # Grab handles from the top axis
        handles, labels = ax_l1_dyn.get_legend_handles_labels()
        
        # Place it at the top center of the figure
        fig_l1_total.legend(handles, labels, loc='upper center', 
                       bbox_to_anchor=(0.5, 1.0), 
                       ncol=len(experiments) + 1, 
                       fontsize=fontsize_legend)

        # Tell tight_layout to leave the top 5% of the figure empty for the legend
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        
        fig_l1_total.savefig(os.path.join(output_dir, 'global_ablation_l1_total_travel.png'), dpi=300)
        plt.close(fig_l1_total)

    # --- PLOT 5: L1 AVERAGE DYNAMIC & STATIC TRAVEL SCORES PER PART ---
    valid_l1_avg_assemblies = [asm for asm in valid_assemblies if 'Original' in plot_data_l1_avg[asm]]
    if valid_l1_avg_assemblies:
        fig_l1_avg, (ax_l1_dyn_avg, ax_l1_stat_avg) = plt.subplots(2, 1, figsize=(max(10, n * 2.8), 11))
        bar_width = 0.8 / (len(experiments) + 1)
        x_indices = np.arange(len(valid_l1_avg_assemblies))
        
        l1_d_avg_orig = [plot_data_l1_avg[asm]['Original']['dyn'] for asm in valid_l1_avg_assemblies]
        l1_s_avg_orig = [plot_data_l1_avg[asm]['Original']['stat'] for asm in valid_l1_avg_assemblies]
        
        r_l1_da_orig = ax_l1_dyn_avg.bar(x_indices, l1_d_avg_orig, width=bar_width, label='Fabrica', color='#1f77b4', edgecolor='black', alpha=0.8)
        r_l1_sa_orig = ax_l1_stat_avg.bar(x_indices, l1_s_avg_orig, width=bar_width, label='Fabrica', color='#1f77b4', edgecolor='black', alpha=0.8)
        ax_l1_dyn_avg.bar_label(r_l1_da_orig, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)
        ax_l1_stat_avg.bar_label(r_l1_sa_orig, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)

        for j, exp in enumerate(experiments):
            lbl = exp['label']
            color = color_map[j % len(color_map)]
            offset = (j + 1) * bar_width
            l1_da_exp = [plot_data_l1_avg[asm].get(lbl, {}).get('dyn', 0.0) for asm in valid_l1_avg_assemblies]
            l1_sa_exp = [plot_data_l1_avg[asm].get(lbl, {}).get('stat', 0.0) for asm in valid_l1_avg_assemblies]
            
            r_l1_da_exp = ax_l1_dyn_avg.bar(x_indices + offset, l1_da_exp, width=bar_width, label=lbl, color=color, edgecolor='black')
            r_l1_sa_exp = ax_l1_stat_avg.bar(x_indices + offset, l1_sa_exp, width=bar_width, label=lbl, color=color, edgecolor='black')
            ax_l1_dyn_avg.bar_label(r_l1_da_exp, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)
            ax_l1_stat_avg.bar_label(r_l1_sa_exp, fmt='%.1f', padding=3, fontsize=fontsize_bar_label)

        ax_l1_dyn_avg.set_title("Average L1 Dynamic Travel Distance", fontsize=fontsize_legend, fontweight='bold')
        ax_l1_dyn_avg.set_xticks(x_indices + (bar_width * len(experiments) / 2))
        ax_l1_dyn_avg.set_xticklabels([a.replace('_', ' ').title() for a in valid_l1_avg_assemblies], fontsize=fontsize_axis_ticks)
        ax_l1_dyn_avg.set_ylabel("Avg Angle Displacement (rad/part)", fontsize=fontsize_axis_label)
        ax_l1_dyn_avg.set_ylim([0, max(max(l1_d_avg_orig), 2.0) * 1.25])
        ax_l1_dyn_avg.grid(axis='y', alpha=0.4, linestyle='--')
        ax_l1_dyn_avg.tick_params(axis='both', labelsize=fontsize_axis_ticks)

        ax_l1_stat_avg.set_title("Average L1 Static Posture Distance", fontsize=fontsize_legend, fontweight='bold')
        ax_l1_stat_avg.set_xticks(x_indices + (bar_width * len(experiments) / 2))
        ax_l1_stat_avg.set_xticklabels([a.replace('_', ' ').title() for a in valid_l1_avg_assemblies], fontsize=fontsize_axis_ticks)
        ax_l1_stat_avg.set_ylabel("Avg Angle Displacement (rad/part)", fontsize=fontsize_axis_label)
        ax_l1_stat_avg.set_ylim([0, max(max(l1_s_avg_orig), 2.0) * 1.25])
        ax_l1_stat_avg.grid(axis='y', alpha=0.4, linestyle='--')
        ax_l1_stat_avg.tick_params(axis='both', labelsize=fontsize_axis_ticks)

        # Grab handles from the top axis
        handles, labels = ax_l1_dyn_avg.get_legend_handles_labels()
        
        # Place it at the top center of the figure
        fig_l1_avg.legend(handles, labels, loc='upper center', 
                       bbox_to_anchor=(0.5, 1.0), 
                       ncol=len(experiments) + 1, 
                       fontsize=fontsize_legend)

        # Tell tight_layout to leave the top 5% of the figure empty for the legend
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        
        fig_l1_avg.savefig(os.path.join(output_dir, 'global_ablation_l1_avg_travel.png'), dpi=300)
        plt.close(fig_l1_avg)

    print("\n" + "="*55)
    print(f"SUCCESS! All assets saved to: {output_dir}/")
    print("  - ablation_joint_differences.csv")
    print("  - ablation_score_differences.csv")
    print("  - global_ablation_kinematics.png")
    print("  - global_ablation_normalized_scores.png")
    print("  - global_ablation_travel_scores.png (L2 Heuristic)")
    print("  - global_ablation_l1_total_travel.png (L1 Physical Total)")
    print("  - global_ablation_l1_avg_travel.png (L1 Physical Per-Part Average)")
    print("="*55)

if __name__ == '__main__':
    main()