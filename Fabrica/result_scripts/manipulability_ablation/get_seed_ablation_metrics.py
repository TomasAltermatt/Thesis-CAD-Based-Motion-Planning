import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import math
import networkx as nx
from scipy.spatial.transform import Rotation as R

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
if project_base_dir not in sys.path:
    sys.path.insert(0, project_base_dir)

from planning.robot.util_arm import get_arm_chain


fontsize_legend = 18
fontsize_axis_label = 14
fontsize_axis_ticks = 16
fontsize_bar_label = 14

# =========================================================================
# EXTRACTION HELPERS
# =========================================================================

def format_assembly_name(asm):
    """Converts folder-style assembly names (e.g. cooling_manifold) to Title Case (Cooling Manifold)."""
    return asm.replace('_', ' ').title()

def extract_manipulability(log_dir):
    """Extracts combined move + hold manipulability curve, interpolated to 100 points."""
    analysis_path = os.path.join(log_dir, 'insertion_analysis.pkl')
    if not os.path.exists(analysis_path): 
        return None
    with open(analysis_path, 'rb') as f: 
        data = pickle.load(f)
        
    x_common = np.linspace(0, 100, 101)
    interp_curves = []
    
    for part, p_data in data.items():
        w_move = p_data['move_manipulability']
        w_hold = p_data['hold_manipulability']
        if len(w_move) == 0: 
            continue
        x_orig = np.linspace(0, 100, len(w_move))
        total_w = np.array(w_move) + np.array(w_hold)
        total_w /= (100**3)  
        interp_curves.append(np.interp(x_common, x_orig, total_w))
        
    if len(interp_curves) == 0: 
        return None
    return np.mean(interp_curves, axis=0)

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

def extract_move_hold_scores(log_dir):
    tree_path = os.path.join(log_dir, 'tree_opt.pkl')
    grasps_path = os.path.join(log_dir, 'grasps.pkl')
    preced_path = os.path.join(log_dir, 'precedence.pkl')
    if not (os.path.exists(tree_path) and os.path.exists(grasps_path) and os.path.exists(preced_path)):
        return None, None
    try:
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

        sum_move_norm, sum_hold_norm = 0.0, 0.0
        num_steps = 0  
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
            sum_move_norm += r_move / max_m
            sum_hold_norm += r_hold / max_h
            curr_node = child_node
            num_steps += 1
        if num_steps > 0:
            sum_move_norm /= num_steps
            sum_hold_norm /= num_steps
        return sum_move_norm, sum_hold_norm
    except Exception:
        return None, None

def extract_tree_metrics(log_dir):
    tree_path = os.path.join(log_dir, 'tree_opt.pkl')
    grasps_path = os.path.join(log_dir, 'grasps.pkl')
    if not (os.path.exists(tree_path) and os.path.exists(grasps_path)):
        return None
        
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
        role_swaps = 0
        grasp_switches = 0
        l1_dyn = 0.0
        l1_stat = 0.0
        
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
                    role_swaps += 1
                    hold_travel = np.linalg.norm(curr_hold_q - rest_q_move, ord=1)
                    deliver_travel = np.linalg.norm(standoff_q - rest_q_move, ord=1)
                    fetch_travel = np.linalg.norm(prev_hold_q - rest_q_move, ord=1)
                else:
                    hold_travel = np.linalg.norm(curr_hold_q - prev_hold_q, ord=1)
                    deliver_travel = np.linalg.norm(standoff_q - rest_q_move, ord=1)
                    fetch_travel = 0.0
                
                if hold_travel > 0.01:
                    grasp_switches += 1
            else:
                hold_travel = 0.0
                deliver_travel = np.linalg.norm(standoff_q - rest_q_move, ord=1)
                fetch_travel = 0.0
                
            l1_dyn += (hold_travel + deliver_travel + fetch_travel + insertion_travel)
            l1_stat += (np.linalg.norm(curr_move_q - rest_q_move, ord=1) + np.linalg.norm(curr_hold_q - rest_q_hold, ord=1))
            
            parent = child
            
        return {
            'role_swaps': role_swaps,
            'grasp_switches': grasp_switches,
            'l1_dynamic': l1_dyn,
            'l1_static': l1_stat
        }
    except Exception:
        return None

def get_stats(data_array, name, metric_name, asm_name):
    s = pd.Series(data_array)
    return {
        'Assembly': asm_name,
        'Metric': metric_name,
        'Pipeline': name,
        'Mean': s.mean(),
        'Std': s.std(),
        'Median': s.median(),
        'Q1': s.quantile(0.25),
        'Q3': s.quantile(0.75),
        'IQR': s.quantile(0.75) - s.quantile(0.25)
    }

# =========================================================================
# MAIN ROUTINE
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Analyze stochastic variance across ablation runs for all metrics.")
    parser.add_argument('--test-prefix', type=str, default='manip_ablation', help="Base name of the log folders (e.g., manip_ablation)")
    args = parser.parse_args()

    base_dir = 'logs'
    output_dir = os.path.join('results', 'stochastic_ablation_summary')
    os.makedirs(output_dir, exist_ok=True)

    experiments = sorted([d for d in os.listdir(base_dir) if d.startswith(args.test_prefix)])
    if not experiments:
        print(f"[!] No experiments found matching prefix: {args.test_prefix}")
        return
        
    print(f"[*] Found {len(experiments)} stochastic runs: {experiments}")

    first_exp_dir = os.path.join(base_dir, experiments[0])
    assemblies = sorted([d for d in os.listdir(first_exp_dir) if os.path.isdir(os.path.join(first_exp_dir, d))])
    
    c_base = '#377EB8' # Fabrica
    c_prop = '#FF7F0E' # Proposed
    
    metric_keys = [
        'manipulability', 
        'move_score', 
        'hold_score', 
        'role_swaps', 
        'grasp_switches', 
        'l1_dynamic', 
        'l1_static'
    ]
    
    metric_labels = {
        'manipulability': 'Avg Insertion Manipulability ($w$)',
        'move_score': 'Normalized Move Score',
        'hold_score': 'Normalized Hold Score',
        'role_swaps': 'Role Swaps Count',
        'grasp_switches': 'Grasp Switches Count',
        'l1_dynamic': 'L1 Dynamic Travel (rad)',
        'l1_static': 'L1 Static Distance (rad)'
    }

    # =========================================================================
    # FAILURE TRACKING
    # =========================================================================
    failure_counts = {
        'Fabrica': {asm: {'grasp_seq_fail': 0, 'motion_fail': 0} for asm in assemblies},
        'Proposed': {asm: {'grasp_seq_fail': 0, 'motion_fail': 0} for asm in assemblies}
    }
    
    for asm in assemblies:
        for exp in experiments:
            orig_dir = os.path.join(base_dir, exp, asm, 'original')
            new_dir = os.path.join(base_dir, exp, asm, 'new')
            
            # Helper to check failures in a specific log directory
            def check_failures(target_dir, pipeline_name):
                # Define exact paths in the main log folder
                tree_png_path = os.path.join(target_dir, 'tree_opt.png')
                tree_pkl_path = os.path.join(target_dir, 'tree_opt.pkl')
                fixture_folder = os.path.join(target_dir, 'fixture')
                motion_file = os.path.join(target_dir, 'motion.pkl')
                
                # 1. Grasp/Sequence failure: Missing tree_opt files
                if not (os.path.exists(tree_png_path) or os.path.exists(tree_pkl_path)):
                    failure_counts[pipeline_name][asm]['grasp_seq_fail'] += 1
                    
                # 2. Motion Plan failure: Fixture folder exists, but motion.pkl is missing
                elif os.path.exists(fixture_folder) and not os.path.exists(motion_file):
                    failure_counts[pipeline_name][asm]['motion_fail'] += 1

            if os.path.exists(orig_dir):
                check_failures(orig_dir, 'Fabrica')
            if os.path.exists(new_dir):
                check_failures(new_dir, 'Proposed')
                
    # Print the report grouped by Pipeline
    print("\n" + "="*55)
    print(" PIPELINE FAILURE REPORT (ACROSS ALL SEEDS)")
    print("="*55)
    
    for pipeline in ['Fabrica', 'Proposed']:
        print(f"\n--- {pipeline.upper()} PIPELINE ---")
        has_failures = False
        
        for asm in assemblies:
            f_grasp = failure_counts[pipeline][asm]['grasp_seq_fail']
            f_motion = failure_counts[pipeline][asm]['motion_fail']
            
            if f_grasp > 0 or f_motion > 0:
                has_failures = True
                print(f"  {format_assembly_name(asm):<20} -> Grasp/Seq Fails: {f_grasp} | Motion Fails: {f_motion}")
                
        if not has_failures:
            print("  No failures detected!")
            
    print("\n" + "="*55 + "\n")

    global_data = {m: {asm: {'orig': [], 'new': []} for asm in assemblies} for m in metric_keys}
    curve_data = {asm: {'orig_curves': [], 'new_curves': []} for asm in assemblies}
    
    group_records = {
        'move_hold_scores': [],
        'l1_distances': [],
        'discrete_switches': []
    }

    for asm in assemblies:
        print(f"--- Processing Assembly: {asm.upper()} ---")
        
        for exp in experiments:
            orig_dir = os.path.join(base_dir, exp, asm, 'original')
            new_dir = os.path.join(base_dir, exp, asm, 'new')
            
            # 1. Manipulability
            orig_curve = extract_manipulability(orig_dir)
            new_curve = extract_manipulability(new_dir)
            if orig_curve is not None:
                global_data['manipulability'][asm]['orig'].append(np.mean(orig_curve))
                curve_data[asm]['orig_curves'].append(orig_curve)
            if new_curve is not None:
                global_data['manipulability'][asm]['new'].append(np.mean(new_curve))
                curve_data[asm]['new_curves'].append(new_curve)
            
            # 2. Move & Hold Scores
            orig_m, orig_h = extract_move_hold_scores(orig_dir)
            new_m, new_h = extract_move_hold_scores(new_dir)
            if orig_m is not None: global_data['move_score'][asm]['orig'].append(orig_m)
            if new_m is not None: global_data['move_score'][asm]['new'].append(new_m)
            if orig_h is not None: global_data['hold_score'][asm]['orig'].append(orig_h)
            if new_h is not None: global_data['hold_score'][asm]['new'].append(new_h)
            
            # 3. Tree Metrics (Swaps, Switches, L1 Travel)
            orig_tree = extract_tree_metrics(orig_dir)
            new_tree = extract_tree_metrics(new_dir)
            if orig_tree:
                global_data['role_swaps'][asm]['orig'].append(orig_tree['role_swaps'])
                global_data['grasp_switches'][asm]['orig'].append(orig_tree['grasp_switches'])
                global_data['l1_dynamic'][asm]['orig'].append(orig_tree['l1_dynamic'])
                global_data['l1_static'][asm]['orig'].append(orig_tree['l1_static'])
            if new_tree:
                global_data['role_swaps'][asm]['new'].append(new_tree['role_swaps'])
                global_data['grasp_switches'][asm]['new'].append(new_tree['grasp_switches'])
                global_data['l1_dynamic'][asm]['new'].append(new_tree['l1_dynamic'])
                global_data['l1_static'][asm]['new'].append(new_tree['l1_static'])

    for asm in assemblies:
        formatted_asm_name = format_assembly_name(asm)
        for m in metric_keys:
            orig_vals = global_data[m][asm]['orig']
            new_vals = global_data[m][asm]['new']
            
            group_key = 'move_hold_scores' if m in ['move_score', 'hold_score'] else \
                        'l1_distances' if m in ['l1_dynamic', 'l1_static'] else \
                        'discrete_switches' if m in ['role_swaps', 'grasp_switches'] else None
            
            if group_key:
                if orig_vals:
                    group_records[group_key].append(get_stats(orig_vals, "Fabrica", metric_labels[m], formatted_asm_name))
                if new_vals:
                    group_records[group_key].append(get_stats(new_vals, "Proposed", metric_labels[m], formatted_asm_name))

    # =========================================================================
    # FOLDER 1: MANIPULABILITY VARIANCE BANDS
    # =========================================================================
    manip_var_dir = os.path.join(output_dir, 'manipulability')
    os.makedirs(manip_var_dir, exist_ok=True)
    
    # NEW: Create a subfolder for individual manipulability plots
    manip_indiv_dir = os.path.join(manip_var_dir, 'individual_plots')
    os.makedirs(manip_indiv_dir, exist_ok=True)
    
    x_common = np.linspace(0, 100, 101)
    
    valid_curve_asms = [asm for asm in assemblies if curve_data[asm]['orig_curves'] or curve_data[asm]['new_curves']]
    if valid_curve_asms:
        n_c = len(valid_curve_asms)
        cols_c = min(3, n_c)
        rows_c = math.ceil(n_c / cols_c) if n_c > 0 else 1
        
        fig_var, axes_var = plt.subplots(rows_c, cols_c, figsize=(6 * cols_c, 4.5 * rows_c), squeeze=False)
        axes_var = axes_var.flatten()
        legend_handles_var = []
        
        for i, asm in enumerate(valid_curve_asms):
            ax = axes_var[i]
            c_info = curve_data[asm]
            line_base, line_prop = None, None
            
            # NEW: Setup individual figure
            fig_ind, ax_ind = plt.subplots(figsize=(7, 5))
            
            if c_info['orig_curves']:
                orig_arr = np.array(c_info['orig_curves'])
                orig_mean = np.mean(orig_arr, axis=0)
                orig_std = np.std(orig_arr, axis=0)
                
                # Plot on global subplot
                line_base, = ax.plot(x_common, orig_mean, color=c_base, linestyle='-', linewidth=2.5, label='Fabrica')
                ax.fill_between(x_common, orig_mean - orig_std, orig_mean + orig_std, color=c_base, alpha=0.2)
                
                # Plot on individual figure
                ax_ind.plot(x_common, orig_mean, color=c_base, linestyle='-', linewidth=2.5, label='Fabrica')
                ax_ind.fill_between(x_common, orig_mean - orig_std, orig_mean + orig_std, color=c_base, alpha=0.2)
                
            if c_info['new_curves']:
                new_arr = np.array(c_info['new_curves'])
                new_mean = np.mean(new_arr, axis=0)
                new_std = np.std(new_arr, axis=0)
                
                # Plot on global subplot
                line_prop, = ax.plot(x_common, new_mean, color=c_prop, linestyle='-', linewidth=2.5, label='Proposed')
                ax.fill_between(x_common, new_mean - new_std, new_mean + new_std, color=c_prop, alpha=0.2)
                
                # Plot on individual figure
                ax_ind.plot(x_common, new_mean, color=c_prop, linestyle='-', linewidth=2.5, label='Proposed')
                ax_ind.fill_between(x_common, new_mean - new_std, new_mean + new_std, color=c_prop, alpha=0.2)
                
            # Global subplot formatting
            ax.set_title(format_assembly_name(asm), fontsize=fontsize_legend, fontweight='bold')
            ax.set_xlabel("Extraction Progress (%)", fontsize=fontsize_axis_label)
            ax.set_ylabel("Yoshikawa Index ($w$)", fontsize=fontsize_axis_label)
            ax.grid(True, alpha=0.3)
            
            # NEW: Individual plot formatting and saving
            #ax_ind.set_title(f"{format_assembly_name(asm)}", fontsize=fontsize_legend, fontweight='bold')
            ax_ind.set_xlabel("Extraction Progress (%)", fontsize=fontsize_axis_label)
            ax_ind.set_ylabel("Yoshikawa Index ($w$)", fontsize=fontsize_axis_label)
            ax_ind.grid(True, alpha=0.3)
            ax_ind.legend(loc='best', fontsize=fontsize_legend-4)
            fig_ind.tight_layout()
            
            ind_path = os.path.join(manip_indiv_dir, f'{asm}_manipulability_variance.png')
            fig_ind.savefig(ind_path, dpi=300)
            plt.close(fig_ind)
            
            if not legend_handles_var and (line_base or line_prop):
                if line_base: legend_handles_var.append(line_base)
                if line_prop: legend_handles_var.append(line_prop)

        for i in range(n_c, len(axes_var)):
            axes_var[i].set_visible(False)

        plt.tight_layout(h_pad=2.0, w_pad=2.0)
        
        # Add the single legend below the title but above the subplots
        if legend_handles_var:
            fig_var.legend(legend_handles_var, ['Fabrica', 'Proposed'], 
                           loc='upper center', 
                           bbox_to_anchor=(0.5, 0.98), 
                           ncol=2, 
                           fontsize=fontsize_legend,
                           frameon=True)
                           
        # Increase the top margin so the subplots don't overlap the legend
        fig_var.subplots_adjust(top=0.88 if rows_c > 1 else 0.82)
        
        remainder_c = n_c % cols_c
        if remainder_c != 0 and rows_c > 1 and cols_c > 1:
            last_row_start_idx = (rows_c - 1) * cols_c
            col_stride = axes_var[1].get_position().x0 - axes_var[0].get_position().x0
            shift = (cols_c - remainder_c) * col_stride / 2.0
            for i in range(last_row_start_idx, n_c):
                pos = axes_var[i].get_position()
                axes_var[i].set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])
                
        var_plot_path = os.path.join(manip_var_dir, 'global_manipulability_variance_bands.png')
        fig_var.savefig(var_plot_path, dpi=300)
        plt.close(fig_var)

    # =========================================================================
    # HELPER TO GENERATE GROUPED BAR SUBPLOTS & INDIVIDUAL PLOTS PER GROUP
    # =========================================================================
    def generate_grouped_subplot_plots(metric_pair, subfolder_name):
        group_dir = os.path.join(output_dir, subfolder_name)
        os.makedirs(group_dir, exist_ok=True)
        indiv_dir = os.path.join(group_dir, 'individual_plots')
        os.makedirs(indiv_dir, exist_ok=True)
        
        valid_asms = [asm for asm in assemblies if global_data[metric_pair[0]][asm]['orig'] or global_data[metric_pair[1]][asm]['orig']]
        if not valid_asms: return

        # 1. Global Multi-Assembly Subplot Figure (2 bar-chart subplots with diagonal labels)
        fig_sub, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(8, len(valid_asms) * 1.8), 9), sharex=True)
        x_indices = np.arange(len(valid_asms))  # <--- Fixed: must be numeric indices for bar charts
        width = 0.35

        for ax, m_key in zip([ax1, ax2], metric_pair):
            orig_means, orig_stds = [], []
            new_means, new_stds = [], []
            
            for asm in valid_asms:
                o_vals = global_data[m_key][asm]['orig']
                n_vals = global_data[m_key][asm]['new']
                orig_means.append(np.mean(o_vals) if o_vals else 0)
                orig_stds.append(np.std(o_vals) if o_vals else 0)
                new_means.append(np.mean(n_vals) if n_vals else 0)
                new_stds.append(np.std(n_vals) if n_vals else 0)
                
            ax.bar(x_indices - width/2, orig_means, width, capsize=4, color=c_base, alpha=0.85, edgecolor='black', label='Fabrica')
            ax.bar(x_indices + width/2, new_means, width,capsize=4, color=c_prop, alpha=0.85, edgecolor='black', label='Proposed')
                         
            ax.set_ylabel(metric_labels[m_key], fontsize=fontsize_axis_label)
            ax.set_title(f"{metric_labels[m_key]}", fontsize=fontsize_legend-2, fontweight='bold')
            ax.grid(axis='y', linestyle='--', alpha=0.5)

        # --- Added back: Set numeric ticks and clean assembly name labels without underscores ---
        ax2.set_xticks(x_indices)
        ax2.set_xticklabels([format_assembly_name(asm) for asm in valid_asms], fontsize=fontsize_axis_ticks, rotation=30, ha='right')

        plt.tight_layout()
        
        # Add ONE single legend for the entire figure at the top
        handles, labels = ax1.get_legend_handles_labels()
        fig_sub.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=fontsize_legend-2, frameon=True)
        fig_sub.subplots_adjust(top=0.85) # Make room for the legend
        
        global_plot_path = os.path.join(group_dir, f'global_{subfolder_name}_subplots.png')
        fig_sub.savefig(global_plot_path, dpi=300)
        plt.close(fig_sub)

        # 2. Individual Assembly Plots
        for asm in valid_asms:
            fig_ind, (ax_i1, ax_i2) = plt.subplots(2, 1, figsize=(5.5, 7), sharex=True)
            
            for ax, m_key in zip([ax_i1, ax_i2], metric_pair):
                o_vals = global_data[m_key][asm]['orig']
                n_vals = global_data[m_key][asm]['new']
                
                o_mean = np.mean(o_vals) if o_vals else 0
                o_std = np.std(o_vals) if o_vals else 0
                n_mean = np.mean(n_vals) if n_vals else 0
                n_std = np.std(n_vals) if n_vals else 0
                
                pipelines = ['Fabrica', 'Proposed']
                means = [o_mean, n_mean]
                stds = [o_std, n_std]
                colors = [c_base, c_prop]
                
                ax.bar(pipelines, means, yerr=stds, capsize=5, color=colors, alpha=0.85, edgecolor='black', width=0.4)
                ax.set_ylabel(metric_labels[m_key], fontsize=fontsize_axis_label)
                ax.set_title(f"{metric_labels[m_key]}", fontsize=fontsize_legend, fontweight='bold')
                ax.grid(axis='y', linestyle='--', alpha=0.5)
                
            fig_ind.suptitle(f"{format_assembly_name(asm)}: Stochastic Variance", fontsize=fontsize_legend, fontweight='bold')
            plt.tight_layout()
            fig_ind.subplots_adjust(top=0.92)
            
            ind_path = os.path.join(indiv_dir, f'{asm}_{subfolder_name}.png')
            fig_ind.savefig(ind_path, dpi=300)
            plt.close(fig_ind)

    # Generate grouped bar subplot plots for Move/Hold and L1 Distances
    generate_grouped_subplot_plots(['move_score', 'hold_score'], 'move_hold_scores')
    generate_grouped_subplot_plots(['l1_dynamic', 'l1_static'], 'l1_distances')

    # =========================================================================
    # EXPORT COMBINED CSVs AND LATEX TABLES FOR EACH GROUP
    # =========================================================================
    for group_key, records in group_records.items():
        if not records: continue
        group_dir = os.path.join(output_dir, group_key)
        os.makedirs(group_dir, exist_ok=True)
        
        df = pd.DataFrame(records)
        df = df[['Assembly', 'Metric', 'Pipeline', 'Mean', 'Std', 'Median', 'Q1', 'Q3', 'IQR']]
        
        csv_path = os.path.join(group_dir, f'{group_key}_stats.csv')
        tex_path = os.path.join(group_dir, f'{group_key}_stats.tex')
        
        df.to_csv(csv_path, index=False)
        
        latex_str = r"\begin{table*}[h]" + "\n" + r"\centering" + "\n" + r"\begin{tabular}{l l l r r r r r r}" + "\n"
        latex_str += r"\toprule" + "\n"
        latex_str += r"\textbf{Assembly} & \textbf{Metric} & \textbf{Pipeline} & \textbf{Mean} & \textbf{Std} & \textbf{Median} & \textbf{$Q_1$} & \textbf{$Q_3$} & \textbf{IQR} \\" + "\n"
        latex_str += r"\midrule" + "\n"
        for _, row in df.iterrows():
            latex_str += f"{row['Assembly']} & {row['Metric']} & {row['Pipeline']} & {row['Mean']:.4f} & {row['Std']:.4f} & {row['Median']:.4f} & {row['Q1']:.4f} & {row['Q3']:.4f} & {row['IQR']:.4f} \\\\\n"
        latex_str += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
        latex_str += f"\\caption{{Statistical summary for {group_key.replace('_', ' ')} across stochastic ablation runs.}}\n"
        latex_str += f"\\label{{tab:stochastic_{group_key}}}\n" + r"\end{table*}" + "\n"
        
        with open(tex_path, 'w') as f:
            f.write(latex_str)

    print(f"\n[+] Processing complete! Assembly names formatted cleanly, diagonal x-axis labels applied, and grouped charts successfully saved to: {output_dir}/")

if __name__ == '__main__':
    main()