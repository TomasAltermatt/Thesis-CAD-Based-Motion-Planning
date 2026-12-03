import os
import re
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def parse_grasp_stats(file_path):
    """
    Parses grasp_stats.txt from either original (baseline) or new (proposed) format.
    Filters out self-part pairs (m_part == h_part) as they are invalid insertion operations.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Stats file not found at: {file_path}")

    grasp_stats = {}
    pair_stats = {}
    handoff_stats = {}
    current_section = None

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if '--- grasp stats ---' in line:
                current_section = 'grasp'
                continue
            elif '--- grasp pair stats ---' in line:
                current_section = 'pair'
                continue
            elif '--- handoff pair stats ---' in line:
                current_section = 'handoff'
                continue

            if current_section == 'grasp':
                m_base = re.match(r'part (\d+):\s*(\d+)\s*move\s*\+\s*(\d+)\s*hold', line)
                m_prop = re.match(r'part (\d+):\s*(\d+)\s*move_R\s*\|\s*(\d+)\s*move_L\s*\|\s*(\d+)\s*hold_R\s*\|\s*(\d+)\s*hold_L', line)

                if m_base:
                    pid = int(m_base.group(1))
                    grasp_stats[pid] = {
                        'type': 'baseline',
                        'move': int(m_base.group(2)),
                        'hold': int(m_base.group(3))
                    }
                elif m_prop:
                    pid = int(m_prop.group(1))
                    grasp_stats[pid] = {
                        'type': 'proposed',
                        'move_R': int(m_prop.group(2)),
                        'move_L': int(m_prop.group(3)),
                        'hold_R': int(m_prop.group(4)),
                        'hold_L': int(m_prop.group(5)),
                        'move_total': int(m_prop.group(2)) + int(m_prop.group(3)),
                        'hold_total': int(m_prop.group(4)) + int(m_prop.group(5))
                    }

            elif current_section == 'pair':
                m_pair = re.match(r'part pair (\d+)-(\d+):\s*(\d+)', line)
                if m_pair:
                    m_part = int(m_pair.group(1))
                    h_part = int(m_pair.group(2))
                    count = int(m_pair.group(3))
                    
                    # OMIT SAME-PART PAIRS (X-X)
                    if m_part != h_part:
                        pair_stats[(m_part, h_part)] = count

            elif current_section == 'handoff':
                m_hand = re.match(r'part base (\d+):\s*(\d+)', line)
                if m_hand:
                    pid = int(m_hand.group(1))
                    count = int(m_hand.group(2))
                    handoff_stats[pid] = count

    return grasp_stats, pair_stats, handoff_stats


def plot_pairwise_boxplot(base_pairs, prop_pairs, output_dir):
    """
    Generates a boxplot matching the global Steel Blue / Orange color scheme.
    Expands the Y-axis downwards so the zero-line and lower whiskers are fully visible.
    """
    base_counts = list(base_pairs.values())
    prop_counts = list(prop_pairs.values())

    fig, ax = plt.subplots(figsize=(5.5, 4.8))

    # Matched Color Palette from score plots
    c_base = '#377EB8'    # Steel Blue (Fabrica)
    c_prop = '#FF7F0E'    # Vibrant Orange (Proposed)

    bplot = ax.boxplot(
        [base_counts, prop_counts],
        patch_artist=True,
        labels=['Fabrica', 'Proposed'],
        widths=0.4,
        showfliers=False,
        medianprops=dict(color='white', linewidth=2.0)
    )

    colors = [c_base, c_prop]
    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('black')
        patch.set_linewidth(1.0)

    for whisker in bplot['whiskers']:
        whisker.set(color='black', linewidth=1.2)
    for cap in bplot['caps']:
        cap.set(color='black', linewidth=1.2)

    ax.set_ylabel('Grasp Pairs per Combination', fontsize=11)
    
    # Dynamically expand Y-axis downward into negative space (~5% of max value)
    all_counts = base_counts + prop_counts
    max_val = max(all_counts) if all_counts else 100
    ax.set_ylim(bottom=-0.05 * max_val)
    
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'pairwise_grasp_boxplot.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[+] Pairwise grasp boxplot saved to: {save_path}")


def plot_bar_charts(base_grasps, prop_grasps, num_parts, output_dir):
    """
    Generates two independent bar charts (Move and Hold) using a matching color palette.
    Adds text labels above each bar showing the total number of grasps.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import os

    fontsize_legend = 11
    fontsize_axis_label = 12
    fontsize_bar_label = 10

    part_ids = np.arange(num_parts)
    width = 0.35

    base_move = np.array([base_grasps[p]['move'] for p in part_ids])
    base_hold = np.array([base_grasps[p]['hold'] for p in part_ids])

    prop_move_R = np.array([prop_grasps[p]['move_R'] for p in part_ids])
    prop_move_L = np.array([prop_grasps[p]['move_L'] for p in part_ids])
    prop_hold_R = np.array([prop_grasps[p]['hold_R'] for p in part_ids])
    prop_hold_L = np.array([prop_grasps[p]['hold_L'] for p in part_ids])
    
    # Totals for the stacked bars
    prop_move_total = prop_move_R + prop_move_L
    prop_hold_total = prop_hold_R + prop_hold_L

    # Consistent Color Scheme:
    c_base = '#377EB8'       # Steel Blue (Fabrica)
    c_arm_R = '#D95F02'      # Deep Orange (New - Right Arm)
    c_arm_L = '#FF9E4A'      # Light Warm Orange (New - Left Arm)

    # ---------------------------------------------------------
    # 1. MOVE GRASPS PLOT
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(part_ids - width/2, base_move, width, label='Fabrica', color=c_base, edgecolor='black', linewidth=0.6)
    ax.bar(part_ids + width/2, prop_move_R, width, label='Proposed (Right Arm)', color=c_arm_R, edgecolor='black', linewidth=0.6)
    ax.bar(part_ids + width/2, prop_move_L, width, bottom=prop_move_R, label='Proposed (Left Arm)', color=c_arm_L, edgecolor='black', linewidth=0.6)

    # Add totals above the bars
    for i in range(num_parts):
        # Fabrica text
        ax.text(part_ids[i] - width/2, base_move[i] + 2, str(base_move[i]), ha='center', va='bottom', fontsize=fontsize_bar_label, fontweight='bold', color='#333333')
        # Proposed text (using the total of the stack)
        ax.text(part_ids[i] + width/2, prop_move_total[i] + 2, str(prop_move_total[i]), ha='center', va='bottom', fontsize=fontsize_bar_label, fontweight='bold', color='#333333')

    ax.set_xlabel('Part ID', fontsize=fontsize_axis_label)
    ax.set_ylabel('Number of Generated Grasps', fontsize=fontsize_axis_label)
    ax.set_xticks(part_ids)
    # Expand y-limit slightly so the top labels don't get cut off
    ax.set_ylim(0, max(max(base_move), max(prop_move_total)) * 1.15)
    ax.legend(fontsize=fontsize_legend, framealpha=0.9)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_move_path = os.path.join(output_dir, 'move_grasp_distribution.png')
    plt.savefig(save_move_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[+] Move grasp distribution bar chart saved to: {save_move_path}")

    # ---------------------------------------------------------
    # 2. HOLD GRASPS PLOT
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(part_ids - width/2, base_hold, width, label='Fabrica', color=c_base, edgecolor='black', linewidth=0.6)
    ax.bar(part_ids + width/2, prop_hold_R, width, label='Proposed (Right Arm)', color=c_arm_R, edgecolor='black', linewidth=0.6)
    ax.bar(part_ids + width/2, prop_hold_L, width, bottom=prop_hold_R, label='Proposed (Left Arm)', color=c_arm_L, edgecolor='black', linewidth=0.6)

    # Add totals above the bars
    for i in range(num_parts):
        # Fabrica text
        ax.text(part_ids[i] - width/2, base_hold[i] + 2, str(base_hold[i]), ha='center', va='bottom', fontsize=fontsize_bar_label, fontweight='bold', color='#333333')
        # Proposed text (using the total of the stack)
        ax.text(part_ids[i] + width/2, prop_hold_total[i] + 2, str(prop_hold_total[i]), ha='center', va='bottom', fontsize=fontsize_bar_label, fontweight='bold', color='#333333')

    ax.set_xlabel('Part ID', fontsize=fontsize_axis_label)
    ax.set_ylabel('Number of Generated Grasps', fontsize=fontsize_axis_label)
    ax.set_xticks(part_ids)
    ax.set_ylim(0, max(max(base_hold), max(prop_hold_total)) * 1.15)
    ax.legend(fontsize=fontsize_legend, framealpha=0.9)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_hold_path = os.path.join(output_dir, 'hold_grasp_distribution.png')
    plt.savefig(save_hold_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[+] Hold grasp distribution bar chart saved to: {save_hold_path}")

def print_totals_summary(base_pairs, prop_pairs, base_handoffs, prop_handoffs):
    """
    Prints total move-hold grasp pairs and total hold-hold handoffs separately to console.
    """
    total_move_hold_base = sum(base_pairs.values())
    total_move_hold_prop = sum(prop_pairs.values())

    total_handoff_base = sum(base_handoffs.values()) if base_handoffs else 0
    total_handoff_prop = sum(prop_handoffs.values()) if prop_handoffs else 0

    print("\n" + "="*55)
    print("         TOTAL PAIRWISE STATISTICS SUMMARY         ")
    print("="*55)
    print("1. MOVE-HOLD GRASP PAIRS (Valid Insertion Steps Only):")
    print(f"   - Fabrica (Baseline) : {total_move_hold_base:,} pairs")
    print(f"   - Proposed (New)     : {total_move_hold_prop:,} pairs")
    print("-" * 55)
    print("2. HOLD-HOLD HANDOFF PAIRS (Re-grasp Operations):")
    print(f"   - Fabrica (Baseline) : {total_handoff_base} pairs (Unsupported)")
    print(f"   - Proposed (New)     : {total_handoff_prop:,} pairs")
    print("="*55 + "\n")


def print_handoff_table(handoff_stats, num_parts):
    print("="*55)
    print("      HANDOFF FEASIBILITY SUMMARY (LaTeX Table)    ")
    print("="*55)
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\begin{tabular}{ccc}")
    print("\\hline")
    print("\\textbf{Base Part} & \\textbf{Baseline Handoffs} & \\textbf{Proposed Handoffs} \\\\")
    print("\\hline")
    for pid in range(num_parts):
        prop_val = handoff_stats.get(pid, 0)
        print(f"Part {pid} & 0 (Unsupported) & {prop_val} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\caption{Handoff pair feasibility comparison per base component.}")
    print("\\end{table}\n")

def export_comprehensive_stats_latex_pairwise_only(base_pairs, prop_pairs, output_dir):
    """
    Computes exact descriptive statistics for pairwise combinations only and exports as a LaTeX table.
    Includes a multi-row header, vertical separator line, and total pairs column.
    """
    import pandas as pd
    import os

    base_pair_vals = list(base_pairs.values())
    prop_pair_vals = list(prop_pairs.values())

    def get_stats(data, name):
        if not data:
            return [name, 0, 0, 0, 0, 0, 0, 0]
        s = pd.Series(data)
        q1 = s.quantile(0.25)
        median = s.median()
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        total = int(s.sum())
        return [name, total, s.mean(), s.std(), median, q1, q3, iqr]
    
    rows_pairwise = [
        get_stats(base_pair_vals, "Fabrica"),
        get_stats(prop_pair_vals, "Proposed"),
    ]

    latex_str = "\\begin{table*}[h]\n"
    latex_str += "\\centering\n"
    # Using 'l|rrrrrrr' for 8 columns total with a vertical line after the first
    latex_str += "\\begin{tabular}{l|rrrrrrr}\n"
    latex_str += "\\toprule\n"
    # Multi-column header over the 7 metric columns
    latex_str += "& \\multicolumn{7}{c}{\\textbf{Grasp Pairs}} \\\\\n"
    # A partial rule under the multi-column header spanning columns 2 through 8
    latex_str += "\\cmidrule{2-8}\n"
    latex_str += "\\textbf{Pipeline} & \\textbf{Total} & \\textbf{Mean} & \\textbf{Std} & \\textbf{Median} & \\textbf{$Q_1$} & \\textbf{$Q_3$} & \\textbf{IQR} \\\\\n"
    latex_str += "\\midrule\n"
    
    for r in rows_pairwise:
        name, total, mean, std, median, q1, q3, iqr = r
        latex_str += f"{name} & {total} & {mean:.1f} & {std:.1f} & {median:.1f} & {q1:.1f} & {q3:.1f} & {iqr:.1f} \\\\\n"
        
    latex_str += "\\bottomrule\n"
    latex_str += "\\end{tabular}\n"
    latex_str += "\\caption{Comprehensive descriptive statistics for pairwise grasp combinations.}\n"
    latex_str += "\\label{tab:comprehensive_grasp_stats_pairwise}\n"
    latex_str += "\\end{table*}\n\n"

    # Save to file
    save_path = os.path.join(output_dir, 'comprehensive_grasp_stats_pairwise.tex')
    with open(save_path, 'w') as f:
        f.write(latex_str)
    
    print(f"[+] Pairwise LaTeX stats table saved to: {save_path}")

def main():
    script_dir = Path(__file__).resolve().parent
    default_target = script_dir.parent / "logs" / "main_ablation60" / "car"

    parser = argparse.ArgumentParser(description="Generate Grasp Result Plots for Thesis.")
    parser.add_argument(
        '--target-dir', 
        type=str, 
        default=str(default_target),
        help="Path to assembly log folder containing 'original' and 'new' subfolders."
    )
    args = parser.parse_args()

    target_path = Path(args.target_dir).resolve()
    orig_file = target_path / "original" / "grasp_stats.txt"
    new_file = target_path / "new" / "grasp_stats.txt"

    assembly_name = target_path.name
    output_dir = script_dir.parent / "results" / 'grasp_data'/ assembly_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading Baseline from: {orig_file}")
    print(f"Reading Proposed from: {new_file}")
    print(f"Saving plots to:       {output_dir}")

    base_grasps, base_pairs, base_handoffs = parse_grasp_stats(orig_file)
    prop_grasps, prop_pairs, prop_handoffs = parse_grasp_stats(new_file)

    num_parts = len(base_grasps)

    # 1. Plot Move & Hold Distribution Bar Charts
    plot_bar_charts(base_grasps, prop_grasps, num_parts, output_dir)

    # 2. Plot Cleaned Pairwise Boxplot
    plot_pairwise_boxplot(base_pairs, prop_pairs, output_dir)

    # 3. Print Console Totals
    print_totals_summary(base_pairs, prop_pairs, base_handoffs, prop_handoffs)

    # 4. Print LaTeX Handoff Table
    print_handoff_table(prop_handoffs, num_parts)

    # 5. Export comprehensive pairwise stats to LaTeX
    export_comprehensive_stats_latex_pairwise_only(base_pairs, prop_pairs, output_dir)


if __name__ == '__main__':
    main()