import os
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def parse_grasp_stats(file_path, pipeline_type):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Stats file not found at: {file_path}")

    stats = {}
    current_section = None

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            if '--- grasp stats ---' in line:
                current_section = 'grasp'
                continue
            elif '---' in line and current_section == 'grasp':
                current_section = None
                continue

            if current_section == 'grasp':
                if pipeline_type == 'original':
                    m = re.match(r'part (\d+):\s*(\d+)\s*move\s*\+\s*(\d+)\s*hold', line)
                    if m:
                        pid = int(m.group(1))
                        stats[pid] = {
                            'move': int(m.group(2)),
                            'hold': int(m.group(3))
                        }
                elif pipeline_type == 'new':
                    m = re.match(r'part (\d+):\s*(\d+)\s*move_R\s*\|\s*(\d+)\s*move_L\s*\|\s*(\d+)\s*hold_R\s*\|\s*(\d+)\s*hold_L', line)
                    if m:
                        pid = int(m.group(1))
                        stats[pid] = {
                            'move_R': int(m.group(2)),
                            'move_L': int(m.group(3)),
                            'hold_R': int(m.group(4)),
                            'hold_L': int(m.group(5)),
                            'move_total': int(m.group(2)) + int(m.group(3)),
                            'hold_total': int(m.group(4)) + int(m.group(5))
                        }
    return stats

def plot_grouped_bars(all_stats, labels, target_parts, metric, output_dir, pipeline_type, assembly_name):
    """Generates standalone individual evolution plots for a single pipeline."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    n_parts = len(target_parts)
    x_indices = np.arange(n_parts)
    n_exp = len(all_stats)
    total_width = 0.8
    width = total_width / n_exp
    offsets = np.linspace(-total_width/2 + width/2, total_width/2 - width/2, n_exp)
    
    colors = plt.cm.tab20(np.linspace(0, 1, 20))

    max_val = 0
    for i, (stats, label) in enumerate(zip(all_stats, labels)):
        x_pos = x_indices + offsets[i]
        
        if pipeline_type == 'new':
            val_R = [stats.get(p, {}).get(f'{metric}_R', 0) for p in target_parts]
            val_L = [stats.get(p, {}).get(f'{metric}_L', 0) for p in target_parts]
            totals = [stats.get(p, {}).get(f'{metric}_total', 0) for p in target_parts]
            
            c_R = colors[i * 2]       
            c_L = colors[(i * 2) + 1] 
            
            ax.bar(x_pos, val_R, width, label=f"{label} (Right)", color=c_R, edgecolor='black', linewidth=0.6)
            ax.bar(x_pos, val_L, width, bottom=val_R, label=f"{label} (Left)", color=c_L, edgecolor='black', linewidth=0.6)
            
            for x, total in zip(x_pos, totals):
                ax.text(x, total + (max(totals) * 0.02 if max(totals) else 1), str(total), ha='center', va='bottom', fontsize=10, color='#333333', rotation=45)
            max_val = max(max_val, max(totals) if totals else 0)
            
        else: 
            values = [stats.get(p, {}).get(metric, 0) for p in target_parts]
            c_base = plt.cm.tab10(i)
            
            ax.bar(x_pos, values, width, label=label, color=c_base, edgecolor='black', linewidth=0.6)
            
            for x, val in zip(x_pos, values):
                ax.text(x, val + (max(values) * 0.02 if max(values) else 1), str(val), ha='center', va='bottom', fontsize=10, color='#333333', rotation=45)
            max_val = max(max_val, max(values) if values else 0)

    #ax.set_title(f"{metric.capitalize()} Grasps Comparison - {assembly_name.capitalize()} ({pipeline_type.capitalize()})", fontweight='bold')
    ax.set_xlabel('Part ID', fontsize=12)
    ax.set_ylabel('Number of Generated Grasps', fontsize=12)
    
    ax.set_xticks(x_indices)
    ax.set_xticklabels([str(p) for p in target_parts])
    
    ax.set_ylim(0, max_val * 1.25)
    ax.legend(fontsize=10, framealpha=0.9, bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'{metric}_grasps.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[+] Saved standalone {pipeline_type} {metric} plot to: {save_path}")

def plot_combined_subplots(all_stats, labels, target_parts, output_dir, pipeline_type, assembly_name):
    """Generates the combined Move/Hold subplot for a single pipeline."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    n_parts = len(target_parts)
    x_indices = np.arange(n_parts)
    n_exp = len(all_stats)
    total_width = 0.8
    width = total_width / n_exp
    offsets = np.linspace(-total_width/2 + width/2, total_width/2 - width/2, n_exp)
    
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    metrics = ['move', 'hold']
    
    for ax, metric in zip(axes, metrics):
        max_val = 0
        for i, (stats, label) in enumerate(zip(all_stats, labels)):
            x_pos = x_indices + offsets[i]
            
            if pipeline_type == 'new':
                val_R = [stats.get(p, {}).get(f'{metric}_R', 0) for p in target_parts]
                val_L = [stats.get(p, {}).get(f'{metric}_L', 0) for p in target_parts]
                totals = [stats.get(p, {}).get(f'{metric}_total', 0) for p in target_parts]
                
                c_R = colors[i * 2]
                c_L = colors[(i * 2) + 1]
                
                lbl_R = f"{label} (Right)" if metric == 'move' else None
                lbl_L = f"{label} (Left)" if metric == 'move' else None
                
                ax.bar(x_pos, val_R, width, label=lbl_R, color=c_R, edgecolor='black', linewidth=0.6)
                ax.bar(x_pos, val_L, width, bottom=val_R, label=lbl_L, color=c_L, edgecolor='black', linewidth=0.6)
                
                for x, total in zip(x_pos, totals):
                    ax.text(x, total + (max(totals) * 0.02 if max(totals) else 1), str(total), ha='center', va='bottom', fontsize=10, color='#333333', rotation=45)
                max_val = max(max_val, max(totals) if totals else 0)
                
            else:
                values = [stats.get(p, {}).get(metric, 0) for p in target_parts]
                c_base = plt.cm.tab10(i)
                lbl = label if metric == 'move' else None
                
                ax.bar(x_pos, values, width, label=lbl, color=c_base, edgecolor='black', linewidth=0.6)
                
                for x, val in zip(x_pos, values):
                    ax.text(x, val + (max(values) * 0.02 if max(values) else 1), str(val), ha='center', va='bottom', fontsize=10, color='#333333', rotation=45)
                max_val = max(max_val, max(values) if values else 0)

        ax.set_title(f"{metric.capitalize()} Grasps", fontweight='bold')
        ax.set_xlabel('Part ID', fontsize=12)
        ax.set_ylabel('Number of Generated Grasps', fontsize=12)
        
        ax.set_xticks(x_indices)
        ax.set_xticklabels([str(p) for p in target_parts])
        
        ax.set_ylim(0, max_val * 1.25)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    fig.legend(fontsize=10, framealpha=0.9, bbox_to_anchor=(0.5, 0.02), loc='upper center', ncol=n_exp)
    #plt.suptitle(f"Grasp Distribution Comparison - {assembly_name.capitalize()} ({pipeline_type.capitalize()})", fontweight='bold', fontsize=14)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95]) 
    
    save_path = os.path.join(output_dir, f'combined_grasps.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[+] Saved combined {pipeline_type} subplot to: {save_path}")

def plot_pipeline_comparison_subplot(orig_stats_list, prop_stats_list, labels, target_parts, metric, output_dir, assembly_name):
    """Generates the cross-pipeline comparison subplot (Original on top, New on bottom) for a specific metric."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    n_parts = len(target_parts)
    x_indices = np.arange(n_parts)
    n_exp = len(labels)
    total_width = 0.8
    width = total_width / n_exp
    offsets = np.linspace(-total_width/2 + width/2, total_width/2 - width/2, n_exp)
    
    colors_orig = plt.cm.tab10(np.linspace(0, 1, 10))
    colors_new = plt.cm.tab20(np.linspace(0, 1, 20))

    pipelines = [('Fabrica Pipeline', orig_stats_list, 'original'), ('Proposed Pipeline', prop_stats_list, 'new')]

    for ax, (pipe_title, stats_list, p_type) in zip(axes, pipelines):
        max_val = 0
        for i, (stats, label) in enumerate(zip(stats_list, labels)):
            x_pos = x_indices + offsets[i]
            
            if p_type == 'new':
                val_R = [stats.get(p, {}).get(f'{metric}_R', 0) for p in target_parts]
                val_L = [stats.get(p, {}).get(f'{metric}_L', 0) for p in target_parts]
                totals = [stats.get(p, {}).get(f'{metric}_total', 0) for p in target_parts]
                
                c_R = colors_new[i * 2]       
                c_L = colors_new[(i * 2) + 1] 
                
                lbl_R = f"{label} (Right)" if ax == axes[0] else None
                lbl_L = f"{label} (Left)" if ax == axes[0] else None
                
                ax.bar(x_pos, val_R, width, label=lbl_R, color=c_R, edgecolor='black', linewidth=0.6)
                ax.bar(x_pos, val_L, width, bottom=val_R, label=lbl_L, color=c_L, edgecolor='black', linewidth=0.6)
                
                for x, total in zip(x_pos, totals):
                    ax.text(x, total + 1, str(total), ha='center', va='bottom', fontsize=10, color='#333333', rotation=45)
                max_val = max(max_val, max(totals) if totals else 0)
                
            else: 
                values = [stats.get(p, {}).get(metric, 0) for p in target_parts]
                lbl = label if ax == axes[0] else None
                
                ax.bar(x_pos, values, width, label=lbl, color=colors_orig[i], edgecolor='black', linewidth=0.6)
                
                for x, val in zip(x_pos, values):
                    ax.text(x, val + 1, str(val), ha='center', va='bottom', fontsize=10, color='#333333', rotation=45)
                max_val = max(max_val, max(values) if values else 0)

        ax.set_title(f"{pipe_title}", fontweight='bold', fontsize=12)
        ax.set_ylabel('Generated Grasps', fontsize=10)
        ax.set_ylim(0, max_val * 1.25 if max_val > 0 else 10)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    axes[1].set_xlabel('Part ID', fontsize=11)
    axes[1].set_xticks(x_indices)
    axes[1].set_xticklabels([str(p) for p in target_parts])

    fig.legend(fontsize=10, framealpha=0.9, bbox_to_anchor=(0.5, 0.02), loc='upper center', ncol=n_exp)
    #plt.suptitle(f"{metric.capitalize()} Grasps Comparison Across Pipelines - {assembly_name.capitalize()}", fontweight='bold', fontsize=13)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95]) 
    
    save_path = os.path.join(output_dir, f'{metric}_grasps_pipeline_comparison.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[+] Saved pipeline comparison subplot for {metric} to: {save_path}")

def main():
    print("\n" + "="*60)
    print("   COMPLETE GRASP EVOLUTION & COMPARISON PLOTTER")
    print("="*60)

    # =================================================================
    # CONFIGURATION BLOCK
    # =================================================================
    study_name = "distance_ablation"
    assembly_name = "car"
    
    # Specify parts to plot as a list of integers, e.g., [3, 4]
    # Leave as an empty list [] to plot ALL parts.
    target_parts = [3, 4] 
    # =================================================================

    labels = ["15 cm", "25 cm", "30 cm", "40 cm"]
    
    orig_experiments = [
        {"path": f"logs/main_ablation60/{assembly_name}/original/grasp_stats.txt", "label": "15 cm"},
        {"path": f"logs/distance_10dx/{assembly_name}/original/grasp_stats.txt", "label": "25 cm"},
        {"path": f"logs/distance_12dx/{assembly_name}/original/grasp_stats.txt", "label": "30 cm"},
        {"path": f"logs/distance_16dx/{assembly_name}/original/grasp_stats.txt", "label": "40 cm"},
    ]
    
    new_experiments = [
        {"path": f"logs/main_ablation60/{assembly_name}/new/grasp_stats.txt", "label": "15 cm"},
        {"path": f"logs/distance_10dx/{assembly_name}/new/grasp_stats.txt", "label": "25 cm"},
        {"path": f"logs/distance_12dx/{assembly_name}/new/grasp_stats.txt", "label": "30 cm"},
        {"path": f"logs/distance_16dx/{assembly_name}/new/grasp_stats.txt", "label": "40 cm"},
    ]

    print(f"Loading data for '{assembly_name.upper()}'...")
    
    # Load Original Pipeline Data
    orig_stats_list = []
    max_part_id = -1
    for exp in orig_experiments:
        try:
            stats = parse_grasp_stats(exp["path"], 'original')
            orig_stats_list.append(stats)
            if stats: max_part_id = max(max_part_id, max(stats.keys()))
        except Exception as e:
            print(f"  [!] Missing original data for {exp['label']}: {e}")

    # Load New Pipeline Data
    prop_stats_list = []
    for exp in new_experiments:
        try:
            stats = parse_grasp_stats(exp["path"], 'new')
            prop_stats_list.append(stats)
            if stats: max_part_id = max(max_part_id, max(stats.keys()))
        except Exception as e:
            print(f"  [!] Missing new data for {exp['label']}: {e}")

    if max_part_id == -1:
        print(f"  [!] No valid data loaded for {assembly_name}. Exiting.\n")
        return

    if not target_parts:
        target_parts = list(range(max_part_id + 1))
        parts_folder_name = "all_parts"
    else:
        parts_folder_name = "parts_" + "_".join(map(str, target_parts))

    # 1. Generate Individual Pipeline Plots (Original & New separately) under assembly/parts/pipeline
    for p_type, stats_list in [('original', orig_stats_list), ('new', prop_stats_list)]:
        if stats_list and any(stats_list):
            out_dir = f"./results/{study_name}/{assembly_name}/{parts_folder_name}/{p_type}"
            os.makedirs(out_dir, exist_ok=True)
            plot_grouped_bars(stats_list, labels, target_parts, 'move', out_dir, p_type, assembly_name)
            plot_grouped_bars(stats_list, labels, target_parts, 'hold', out_dir, p_type, assembly_name)
            plot_combined_subplots(stats_list, labels, target_parts, out_dir, p_type, assembly_name)

    # 2. Generate Cross-Pipeline Comparison Subplots under assembly/parts/pipeline_comparison
    if orig_stats_list and prop_stats_list:
        comp_dir = f"./results/{study_name}/{assembly_name}/{parts_folder_name}/pipeline_comparison"
        os.makedirs(comp_dir, exist_ok=True)
        plot_pipeline_comparison_subplot(orig_stats_list, prop_stats_list, labels, target_parts, 'move', comp_dir, assembly_name)
        plot_pipeline_comparison_subplot(orig_stats_list, prop_stats_list, labels, target_parts, 'hold', comp_dir, assembly_name)
    
    print("=" * 60)
    print(f"All individual and comparison plots saved successfully under:\n./results/{study_name}/{assembly_name}/{parts_folder_name}/")

if __name__ == '__main__':
    main()