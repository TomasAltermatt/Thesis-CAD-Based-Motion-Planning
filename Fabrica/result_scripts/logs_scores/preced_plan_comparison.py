import os
import json
import argparse
import sys

project_base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
sys.path.insert(0, project_base_dir)

def format_time(val):
    """Formats numeric time values cleanly to 2 decimal places."""
    if isinstance(val, (int, float)):
        return f"{val:.2f}"
    return str(val)

def main(test_name):
    base_dir = os.path.join('logs', test_name)
    if not os.path.exists(base_dir):
        print(f"Directory {base_dir} not found.")
        return

    assemblies = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    num_assemblies = len(assemblies)
    
    # Dynamically size column alignment to match the number of assemblies
    col_spec = "l | " + " ".join(["c"] * num_assemblies)
    assembly_headers = " & ".join([a.replace('_', ' ').title() for a in assemblies])
    
    orig_data = ['Fabrica']
    proposed_data = ['Proposed']
    delta_data = ['Absolute Difference']
    delta_data_rel = ['Relative Difference (\\%)']

    for assembly in assemblies:
        orig_path = os.path.join(base_dir, assembly, 'original', 'stats.json')
        new_path = os.path.join(base_dir, assembly, 'new', 'stats.json')
        
        orig_stats, new_stats = {}, {}
        if os.path.exists(orig_path):
            with open(orig_path, 'r') as f:
                orig_stats = json.load(f)
        if os.path.exists(new_path):
            with open(new_path, 'r') as f:
                new_stats = json.load(f)

        orig_preced = orig_stats.get('preced_plan', {})
        new_preced = new_stats.get('preced_plan', {})

        orig_time = orig_preced.get('time', 'N/A')
        orig_sims = orig_preced.get('total_simulations', 'N/A')
        new_time = new_preced.get('time', 'N/A')
        new_sims = new_preced.get('total_simulations', 'N/A')

        orig_data.append(f"{format_time(orig_time)} ({orig_sims})")
        proposed_data.append(f"{format_time(new_time)} ({new_sims})")
        
        if isinstance(orig_time, (int, float)) and isinstance(new_time, (int, float)):
            d_time_str = f"{float(new_time) - float(orig_time):+.2f}"
        else:
            d_time_str = "N/A"
            
        if isinstance(orig_sims, (int, float)) and isinstance(new_sims, (int, float)):
            d_sims_str = f"{int(new_sims) - int(orig_sims):+d}"
        else:
            d_sims_str = "N/A"
            
        delta_data.append(f"{d_time_str} ({d_sims_str})")

        if isinstance(orig_time, (int, float)) and isinstance(new_time, (int, float)) and float(orig_time) != 0:
            rel_diff = 100 * (float(new_time) - float(orig_time)) / float(orig_time)
            delta_data_rel.append(f"{rel_diff:.2f}")
        else:
            delta_data_rel.append("N/A")

    # Format rows into LaTeX lines
    data_rows = [orig_data, proposed_data, delta_data, delta_data_rel]
    rows_block = "\n".join(["        " + " & ".join(row) + " \\\\" for row in data_rows])

    latex_table = f"""\\begin{{table}}[htbp]
    \\centering
    \\begin{{adjustbox}}{{width=\\textwidth}}
    \\begin{{tabular}}{{{col_spec}}}
        \\toprule
        \\multirow{{2}}{{*}}{{\\textbf{{Pipeline}}}} & \\multicolumn{{{num_assemblies}}}{{c}}{{\\textbf{{Precedence Planning Time (s) (Simulations)}}}} \\\\
        & {assembly_headers} \\\\
        \\midrule
{rows_block}
        \\bottomrule
    \\end{{tabular}}
    \\end{{adjustbox}}
    \\caption{{Precedence Planning performance for Fabrica/Proposed pipelines}}
    \\label{{tab:preced_timesim_compare}}
\\end{{table}}
"""

    results_dir = os.path.join('results', test_name, 'tex_reports')
    os.makedirs(results_dir, exist_ok=True)
    output_filepath = os.path.join(results_dir, 'preced_plan_comparison.tex')
    
    with open(output_filepath, 'w') as f:
        f.write(latex_table)
        
    print(f"Successfully exported LaTeX table to {output_filepath}\n")
    print(latex_table)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('test_name', type=str, help='Name of the test directory')
    args = parser.parse_args()
    main(args.test_name)