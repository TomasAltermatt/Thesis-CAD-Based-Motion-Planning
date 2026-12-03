import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import math
import argparse


fontsize_legend = 16
fontsize_axis_label = 14
fontsize_axis_ticks = 16
fontsize_bar_label = 14

def generate_comparative_plots(base_dir, test_name, assembly_name, global_orig_dict, global_new_dict):
    orig_path = os.path.join(base_dir, assembly_name, 'original', 'insertion_analysis.pkl')
    new_path = os.path.join(base_dir, assembly_name, 'new', 'insertion_analysis.pkl')
    
    orig_data, new_data = {}, {}
    if os.path.exists(orig_path):
        with open(orig_path, 'rb') as f: orig_data = pickle.load(f)
    if os.path.exists(new_path):
        with open(new_path, 'rb') as f: new_data = pickle.load(f)
        
    parts = list(dict.fromkeys(list(orig_data.keys()) + list(new_data.keys())))
    if not parts: return

    base_results_dir = os.path.join('results', test_name, 'insertion_plots')
    overlay_dir = os.path.join(base_results_dir, 'overlay_comparisons')
    subplots_dir = os.path.join(base_results_dir, 'subplot_comparisons')
    individual_dir = os.path.join(base_results_dir, 'individual_parts', assembly_name)
    
    os.makedirs(overlay_dir, exist_ok=True)
    os.makedirs(subplots_dir, exist_ok=True)
    os.makedirs(individual_dir, exist_ok=True)

    def plot_lines_for_part(ax, data, part, is_new):
        if part not in data: return
        w_move = np.array(data[part]['move_manipulability'])/(100**3)
        w_hold = np.array(data[part]['hold_manipulability'])/(100**3)
        x_norm = np.linspace(0, 100, len(w_move))
        
        color = '#ff7f0e' if is_new else '#1f77b4'
        prefix = 'Proposed' if is_new else 'Fabrica'
        
        ax.plot(x_norm, w_move, color=color, linewidth=2.5, label=f"{prefix} Move ")
        ax.plot(x_norm, w_hold, color=color, linestyle='--', linewidth=2.5, alpha=0.7, label=f"{prefix} Hold")

    # Common X-axis for interpolating the assembly averages
    x_common = np.linspace(0, 100, 101)
    assembly_orig_interp = []
    assembly_new_interp = []

    # 1. OVERLAY MODE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(parts)))
    
    for i, part in enumerate(parts):
        if part in orig_data:
            w_m = np.array(orig_data[part]['move_manipulability']) /(100**3)
            w_h = np.array(orig_data[part]['hold_manipulability']) /(100**3)
            x = np.linspace(0, 100, len(w_m))
            line, = ax1.plot(x, w_m, color=colors[i], linewidth=2, label=part, alpha=0.8)
            ax1.plot(x, w_h, '--', color=line.get_color(), linewidth=2, alpha=0.4)
            
            # Accumulate Total Manipulability for this assembly's average
            total_w = np.array(w_m) + np.array(w_h)
            assembly_orig_interp.append(np.interp(x_common, x, total_w))
            
        if part in new_data:
            w_m = np.array(new_data[part]['move_manipulability']) /(100**3)
            w_h = np.array(new_data[part]['hold_manipulability']) /(100**3)
            x = np.linspace(0, 100, len(w_m))
            line, = ax2.plot(x, w_m, color=colors[i], linewidth=2, label=part, alpha=0.8)
            ax2.plot(x, w_h, '--', color=line.get_color(), linewidth=2, alpha=0.4)
            
            # Accumulate Total Manipulability for this assembly's average
            total_w = np.array(w_m) + np.array(w_h)
            assembly_new_interp.append(np.interp(x_common, x, total_w))

    # Store the final averaged arrays for the global plot
    if assembly_orig_interp:
        global_orig_dict[assembly_name] = np.mean(assembly_orig_interp, axis=0)
    if assembly_new_interp:
        global_new_dict[assembly_name] = np.mean(assembly_new_interp, axis=0)

    fig.suptitle(f"Extraction Stroke Manipulability: {assembly_name.upper()}", fontsize=18, fontweight='bold')
    ax1.set_title("ORIGINAL PIPELINE", fontsize=14, fontweight='bold')
    ax2.set_title("NEW PIPELINE", fontsize=14, fontweight='bold')
    for ax in [ax1, ax2]:
        ax.set_xlabel("Extraction Progress (%)", fontsize=12)
        ax.set_ylabel("Yoshikawa Index (w)", fontsize=12)
        ax.grid(True, alpha=0.3)
    
    ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig.subplots_adjust(top=0.88)
    plt.savefig(os.path.join(overlay_dir, f'{assembly_name}_overlay_comparison.png'), dpi=300)
    plt.close()

    # 2. SUBPLOTS MODE
    n = len(parts)
    cols = min(3, n)
    rows = math.ceil(n / cols) if n > 0 else 1
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
    axes = axes.flatten()
    parts_sorted = sorted(parts)
    
    for i, part in enumerate(parts_sorted):
        is_base = (part in orig_data and orig_data[part].get('is_base_part')) or \
                    (part in new_data and new_data[part].get('is_base_part'))
        
        plot_lines_for_part(axes[i], orig_data, part, is_new=False)
        plot_lines_for_part(axes[i], new_data, part, is_new=True)
        
        title = f"Part: {part} (Base)" if is_base else f"Part: {part}"
        axes[i].set_title(title, fontsize=fontsize_legend, fontweight='bold')
        axes[i].set_xlabel("Extraction Progress (%)", fontsize=fontsize_axis_label)
        axes[i].set_ylabel("Yoshikawa Index (w)", fontsize=fontsize_axis_label)
        axes[i].tick_params(labelsize=fontsize_axis_ticks)
        axes[i].grid(True, alpha=0.4)
        #axes[i].legend(fontsize=fontsize_legend)
        
    for i in range(len(parts), len(axes)): axes[i].set_visible(False)

    # Grab handles from the top axis
    handles, labels = axes[0].get_legend_handles_labels()
    
    # Place it at the top center of the figure
    fig.legend(handles, labels, loc='upper center', 
                    bbox_to_anchor=(0.5, 1.0), 
                    ncol=4, 
                    fontsize=fontsize_legend)

    # Tell tight_layout to leave the top 5% of the figure empty for the legend
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.subplots_adjust(top=0.92 if rows > 1 else 0.85)
    fig.savefig(os.path.join(subplots_dir, f'{assembly_name}_subplots_grid.png'), dpi=300)
    plt.close()

    # 3. INDIVIDUAL MODE
    for part in parts:
        is_base = (part in orig_data and orig_data[part].get('is_base_part')) or \
                  (part in new_data and new_data[part].get('is_base_part'))
                  
        plt.figure(figsize=(9, 6))
        plot_lines_for_part(plt.gca(), orig_data, part, is_new=False)
        plot_lines_for_part(plt.gca(), new_data, part, is_new=True)
        
        title_prefix = "Insertion Kinematics"
        plt.title(f"{title_prefix}: {part} ({assembly_name.upper()})", fontsize=fontsize_axis_label, fontweight='bold')
        plt.xlabel("Stroke Progress (%)", fontsize=fontsize_axis_label)
        plt.ylabel("Yoshikawa Index (w)", fontsize=fontsize_axis_label)
        plt.grid(True, alpha=0.4)
        plt.legend(fontsize=fontsize_legend-2, loc='best')
        plt.tight_layout(h_pad=2, w_pad=2)

        
        
        filename = f"{part.replace('/', '_').replace(' ', '_')}_comparison.png"
        plt.savefig(os.path.join(individual_dir, filename), dpi=300)
        plt.close()

def generate_global_summary_plot(test_name, global_orig_dict, global_new_dict):
    """Generates a grid of subplots showing the average system manipulability per assembly."""
    all_assemblies = sorted(list(set(list(global_orig_dict.keys()) + list(global_new_dict.keys()))))
    if not all_assemblies: return
    
    n = len(all_assemblies)
    cols = min(3, n)
    rows = math.ceil(n / cols) if n > 0 else 1
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
    axes = axes.flatten()
    x_common = np.linspace(0, 100, 101)
    
    for i, assembly in enumerate(all_assemblies):
        ax = axes[i]
        
        # Plot Original as blue dashed
        if assembly in global_orig_dict:
            ax.plot(x_common, global_orig_dict[assembly], color='#1f77b4', linestyle='--', linewidth=2.5, alpha=0.8, label='Fabrica')
            
        # Plot Proposed as orange solid
        if assembly in global_new_dict:
            ax.plot(x_common, global_new_dict[assembly], color='#ff7f0e', linestyle='-', linewidth=3.5, label='Proposed')

        title = f'{assembly.replace("_", " ").title()}'
        ax.set_title(title, fontsize=fontsize_axis_label+2, fontweight='bold')
        ax.set_xlabel("Extraction Progress (%)", fontsize=fontsize_axis_label)
        ax.set_ylabel("Avg Total Manipulability ($w_{move} + w_{hold}$)", fontsize=fontsize_axis_label)
        ax.tick_params(labelsize=fontsize_axis_label)
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize=fontsize_legend)
        
    for i in range(len(all_assemblies), len(axes)):
        axes[i].set_visible(False)
        
    #fig.suptitle("Average Insertion Kinematics per Assembly", fontsize=20, fontweight='bold')
    plt.tight_layout(h_pad=2, w_pad=2)
    fig.subplots_adjust(top=0.92 if rows > 1 else 0.85)
    
    # --- CENTER INCOMPLETE LAST ROW (RUNS LAST) ---
    remainder = n % cols
    if remainder != 0 and rows > 1 and cols > 1:
        last_row_start_idx = (rows - 1) * cols
        col_stride = axes[1].get_position().x0 - axes[0].get_position().x0
        shift = (cols - remainder) * col_stride / 2.0
        
        for i in range(last_row_start_idx, n):
            pos = axes[i].get_position()
            axes[i].set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])
    # ---------------------------------------------
    
    save_path = os.path.join('results', test_name, 'insertion_plots', 'global_average_insertion.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Generated global summary plot: {save_path}")

def generate_global_difference_plot(test_name, global_orig_dict, global_new_dict):
    """Generates a grid of subplots showing the numerical difference (Proposed - Original) per assembly."""
    all_assemblies = sorted(list(set(list(global_orig_dict.keys()) + list(global_new_dict.keys()))))
    if not all_assemblies: return
    
    n = len(all_assemblies)
    cols = min(3, n)
    rows = math.ceil(n / cols) if n > 0 else 1
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
    axes = axes.flatten()
    x_common = np.linspace(0, 100, 101)
    
    for i, assembly in enumerate(all_assemblies):
        ax = axes[i]
        
        if assembly in global_orig_dict and assembly in global_new_dict:
            diff = global_new_dict[assembly] - global_orig_dict[assembly]
            ax.plot(x_common, diff, color='#2ca02c', linestyle='-', linewidth=2.5, label='Delta ($\Delta w$ = Proposed - Orig)')
            ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
            
        ax.set_title(assembly.upper(), fontsize=14, fontweight='bold')
        ax.set_xlabel("Extraction Progress (%)", fontsize=12)
        ax.set_ylabel("Manipulability Increase ($\Delta w$)", fontsize=12)
        ax.grid(True, alpha=0.4)
        ax.legend()
        
    for i in range(len(all_assemblies), len(axes)):
        axes[i].set_visible(False)
        
    plt.tight_layout()
    fig.subplots_adjust(top=0.92 if rows > 1 else 0.85)
    
    remainder = n % cols
    if remainder != 0 and rows > 1 and cols > 1:
        last_row_start_idx = (rows - 1) * cols
        col_stride = axes[1].get_position().x0 - axes[0].get_position().x0
        shift = (cols - remainder) * col_stride / 2.0
        
        for i in range(last_row_start_idx, n):
            pos = axes[i].get_position()
            axes[i].set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])
    
    save_path = os.path.join('results', test_name, 'insertion_plots', 'global_average_difference.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Generated global difference summary plot: {save_path}")

def print_improvements_table(global_orig_dict, global_new_dict, w_sys_max=0.264):
    """Calculates and prints Absolute, Algorithmic, and Capacity improvements."""
    print("\n" + "="*115)
    print(f"{'ASSEMBLY':<18} | {'ABSOLUTE (Δw)':<28} | {'ALGORITHMIC (Rel to Orig)':<30} | {'CAPACITY (Rel to Max)'}")
    print("-" * 115)
    
    all_assemblies = sorted(list(set(list(global_orig_dict.keys()) + list(global_new_dict.keys()))))
    for assembly in all_assemblies:
        if assembly in global_orig_dict and assembly in global_new_dict:
            orig_arr = global_orig_dict[assembly]
            new_arr = global_new_dict[assembly]
            diff_arr = new_arr - orig_arr
            
            # 1. Absolute Improvement (Raw Δw)
            avg_diff = np.mean(diff_arr)
            min_diff = np.min(diff_arr)
            
            # 2. Algorithmic Improvement (against original baseline)
            avg_orig = np.mean(orig_arr)
            algo_avg_pct = (avg_diff / avg_orig) * 100
            # Point-wise minimum for true worst-case relative performance
            algo_min_pct = np.min(diff_arr / orig_arr) * 100 
            
            # 3. Hardware Capacity Expansion (against w_sys_max = 0.264)
            cap_avg_pct = (avg_diff / w_sys_max) * 100
            cap_min_pct = (min_diff / w_sys_max) * 100
            
            abs_str = f"Avg: +{avg_diff:.4f} / Min: +{min_diff:.4f}"
            algo_str = f"Avg: +{algo_avg_pct:>5.1f}% / Min: +{algo_min_pct:>5.1f}%"
            cap_str = f"Avg: {cap_avg_pct:>5.1f}% / Min: {cap_min_pct:>5.1f}%"
            
            print(f"{assembly.upper():<18} | {abs_str:<28} | {algo_str:<30} | {cap_str}")
    print("="*115 + "\n")

def export_improvements_latex_table(test_name, global_orig_dict, global_new_dict, w_sys_max=0.2634):
    """Calculates Absolute, Relative, and Max Capacity improvements and exports them directly to a LaTeX table."""
    tex_lines = [
        "% Improvement Table",
        "\\begin{table}[htbp]",
        "    \\centering",
        "    \\begin{adjustbox}{width=\\textwidth}",
        "    \\begin{tabular}{l | c c c }",
        "    \\toprule",
        "    \\textbf{Assembly} & Absolute (Avg/Min) [-]& Relative (Avg/Min) [\\%] & Respect to $2\\cdot w_{max}$ (Avg/Min) [\\%] \\\\",
        "    \\midrule"
    ]
    
    all_assemblies = sorted(list(set(list(global_orig_dict.keys()) + list(global_new_dict.keys()))))
    for assembly in all_assemblies:
        if assembly in global_orig_dict and assembly in global_new_dict:
            orig_arr = global_orig_dict[assembly]
            new_arr = global_new_dict[assembly]
            diff_arr = new_arr - orig_arr
            
            # 1. Absolute Improvement (Raw Δw)
            avg_diff = np.mean(diff_arr)
            min_diff = np.min(diff_arr)
            
            # 2. Algorithmic Improvement (against original baseline)
            avg_orig = np.mean(orig_arr)
            algo_avg_pct = (avg_diff / avg_orig) * 100
            algo_min_pct = np.min(diff_arr / orig_arr) * 100 
            
            # 3. Hardware Capacity Expansion (against w_sys_max)
            cap_avg_pct = (avg_diff / w_sys_max) * 100
            cap_min_pct = (min_diff / w_sys_max) * 100
            
            assembly_name_formatted = assembly.replace('_', ' ').title()
            
            # Format row matching requested LaTeX table output
            tex_lines.append(
                f"    {assembly_name_formatted} & {avg_diff:.4f} / {min_diff:.4f} & {algo_avg_pct:.1f} / {algo_min_pct:.1f} & {cap_avg_pct:.1f} / {cap_min_pct:.1f}\\\\"
            )
            
    tex_lines.extend([
        "    \\bottomrule",
        "    \\end{tabular}",
        "    \\end{adjustbox}",
        "    \\caption{Absolute and Relative Manipulability Improvements for Proposed Pipeline}",
        "    \\label{tab:manip_improvements}",
        "\\end{table}"
    ])
    # Save the generated table to the results directory
    results_dir = os.path.join('results', test_name)
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(results_dir, 'manip_improvements.tex')
    
    with open(output_path, 'w') as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f"[+] Exported LaTeX Manipulability Improvements table to: {output_path}")

def main(test_name):
    base_dir = os.path.join('logs', test_name)
    if not os.path.exists(base_dir): return
    
    global_orig_dict = {}
    global_new_dict = {}
    
    for assembly in [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]:
        generate_comparative_plots(base_dir, test_name, assembly, global_orig_dict, global_new_dict)
        
    generate_global_summary_plot(test_name, global_orig_dict, global_new_dict)
    generate_global_difference_plot(test_name, global_orig_dict, global_new_dict)
    
    # Print unified metrics table to console
    print_improvements_table(global_orig_dict, global_new_dict, w_sys_max=0.2634)
    
    # NEW: Export to .tex file
    print("[+] Exporting LaTeX table of improvements...")
    export_improvements_latex_table(test_name, global_orig_dict, global_new_dict, w_sys_max=0.2634)
    
    print(f"All comparative insertion plots safely routed to results/{test_name}/insertion_plots/")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('test_name', type=str)
    args = parser.parse_args()
    main(args.test_name)