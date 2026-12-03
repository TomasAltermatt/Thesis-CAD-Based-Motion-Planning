import os
import json
import argparse
import sys

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, project_base_dir)

def format_pair(orig_val, new_val, decimals=2):
    """Formats two runtime values as 'orig / new', bolding the lower value."""
    is_orig_num = isinstance(orig_val, (int, float))
    is_new_num = isinstance(new_val, (int, float))
    
    # Round first so bolding matches the visually displayed numbers
    o_rnd = round(orig_val, decimals) if is_orig_num else None
    n_rnd = round(new_val, decimals) if is_new_num else None
    
    o_str = f"{o_rnd:.{decimals}f}" if is_orig_num else str(orig_val)
    n_str = f"{n_rnd:.{decimals}f}" if is_new_num else str(new_val)
    
    if is_orig_num and is_new_num:
        if o_rnd < n_rnd:
            return f"\\textbf{{{o_str}}} / {n_str}"
        elif n_rnd < o_rnd:
            return f"{o_str} / \\textbf{{{n_str}}}"
            
    return f"{o_str} / {n_str}"

def main(test_name):
    base_dir = os.path.join('logs', test_name)
    if not os.path.exists(base_dir):
        print(f"Directory {base_dir} not found.")
        return

    # Sort assemblies alphabetically for deterministic table ordering
    assemblies = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    phases = ['preced_plan', 'grasp_gen', 'seq_plan', 'seq_opt', 'fixture_gen', 'motion_plan']
    
    latex_rows = []

    for assembly in assemblies:
        # Format assembly name cleanly (e.g., 'cooling_manifold' -> 'Cooling Manifold')
        clean_name = assembly.replace('_', ' ').title()
        row_cells = [clean_name]
        
        orig_path = os.path.join(base_dir, assembly, 'original', 'stats.json')
        new_path = os.path.join(base_dir, assembly, 'new', 'stats.json')
        
        orig_stats, new_stats = {}, {}
        if os.path.exists(orig_path):
            with open(orig_path, 'r') as f:
                orig_stats = json.load(f)
        if os.path.exists(new_path):
            with open(new_path, 'r') as f:
                new_stats = json.load(f)
                
        orig_total = 0.0
        new_total = 0.0
        valid_orig_total = True
        valid_new_total = True

        for phase in phases:
            orig_time = orig_stats.get(phase, {}).get('time', 'N/A')
            new_time = new_stats.get(phase, {}).get('time', 'N/A')
            
            if isinstance(orig_time, (int, float)):
                orig_total += orig_time
            else:
                valid_orig_total = False
                
            if isinstance(new_time, (int, float)):
                new_total += new_time
            else:
                valid_new_total = False

            row_cells.append(format_pair(orig_time, new_time))
            
        # Append the Total column
        final_orig_total = orig_total if valid_orig_total else 'N/A'
        final_new_total = new_total if valid_new_total else 'N/A'
        row_cells.append(format_pair(final_orig_total, final_new_total))
        
        latex_rows.append("        " + " & ".join(row_cells) + " \\\\")

    # Construct the complete LaTeX table
    rows_block = "\n".join(latex_rows)
    latex_table = f"""\\begin{{table}}[htbp]
    \\centering 
    \\begin{{adjustbox}}{{width=\\textwidth}}
    \\begin{{tabular}}{{l | c c c c c c | c}}
        \\toprule
        \\multirow{{2}}{{*}}{{\\textbf{{Assembly}}}} & \\multicolumn{{7}}{{c}}{{\\textbf{{Runtime (s) (Fabrica/Proposed)}}}} \\\\
        \\cmidrule{{2-8}}
        & Prec & Grasp & Seq Plan & Seq Opt & Fixture & Motion & \\textbf{{Total}} \\\\
        \\midrule
{rows_block}
        \\bottomrule
    \\end{{tabular}}
    \\end{{adjustbox}}
    \\caption{{Runtime Comparisons for Fabrica/Proposed pipelines}}
    \\label{{tab:time_comparison}}
\\end{{table}}
"""

    # --- ROUTED TO TEX DIRECTORY ---
    results_dir = os.path.join('results', test_name, 'tex_reports')
    os.makedirs(results_dir, exist_ok=True)
    output_filepath = os.path.join(results_dir, 'time_comparisons.tex')
    
    with open(output_filepath, 'w') as f:
        f.write(latex_table)
        
    print(f"Successfully exported LaTeX table to {output_filepath}\n")
    print(latex_table)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('test_name', type=str, help='Name of the test directory')
    args = parser.parse_args()
    main(args.test_name)