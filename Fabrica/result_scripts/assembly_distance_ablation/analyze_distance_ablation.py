import os
import pickle
import pandas as pd
import json

def check_pipeline_status(folder_path):
    if not os.path.exists(folder_path):
        return {"Failure Stage": "Missing Folder", "Role Swaps": "-"}
        
    stats_path = os.path.join(folder_path, 'stats.json')
    tree_opt_path = os.path.join(folder_path, 'tree_opt.pkl')
    fixture_dir = os.path.join(folder_path, 'fixture')
    motion_path = os.path.join(folder_path, 'motion.pkl')
    
    stats = {}
    if os.path.exists(stats_path):
        try:
            with open(stats_path, 'r') as f:
                stats = json.load(f)
        except Exception:
            pass
            
    # 1. Grasp Gen Check
    if 'grasp_gen' not in stats or not stats['grasp_gen'].get('success', False):
        return {"Failure Stage": "Grasp Gen", "Role Swaps": "-"}
        
    # 2. Sequence Planning Check
    if 'seq_plan' not in stats or not stats['seq_plan'].get('success', False):
        return {"Failure Stage": "Seq Plan", "Role Swaps": "-"}
        
    # 3. Sequence Optimization Check
    if not os.path.exists(tree_opt_path):
        return {"Failure Stage": "Seq Opt", "Role Swaps": "-"}
        
    # Extract role swaps dynamically
    swaps = 0
    try:
        with open(tree_opt_path, 'rb') as f:
            tree = pickle.load(f)
        root_nodes = [n for n, d in tree.in_degree() if d == 0]
        if root_nodes:
            curr = root_nodes[0]
            prev_hold_side = None
            while tree.out_degree(curr) > 0:
                child = list(tree.successors(curr))[0]
                hold_grasp_id = tree.edges[curr, child]['hold_grasp_id']
                hold_side = hold_grasp_id.split('_')[-1]
                if prev_hold_side is not None and hold_side != prev_hold_side:
                    swaps += 1
                prev_hold_side = hold_side
                curr = child
    except Exception:
        swaps = 0
            
    # 4. Fixture Gen Check
    if not os.path.exists(fixture_dir):
        return {"Failure Stage": "Fixture Gen", "Role Swaps": swaps}
        
    # 5. Motion Plan Check
    if not os.path.exists(motion_path):
        return {"Failure Stage": "Motion Plan", "Role Swaps": swaps}
        
    return {"Failure Stage": "-", "Role Swaps": swaps}

def generate_grouped_latex(df, latex_path):
    latex_lines = []
    latex_lines.append(r"\begin{table}[htbp]")
    latex_lines.append(r"\centering")
    latex_lines.append(r"\begin{tabular}{llccc}")
    latex_lines.append(r"\toprule")
    latex_lines.append(r"\textbf{Assembly} & \textbf{Pipeline} & \textbf{Distance} & \textbf{Failure Stage} & \textbf{Role Swaps} \\")
    latex_lines.append(r"\midrule")
    
    distance_order = ['25 cm', '30 cm', '40 cm']
    df['Experiment'] = pd.Categorical(df['Experiment'], categories=distance_order, ordered=True)
    
    df_sorted = df.sort_values(by=['Assembly', 'Pipeline', 'Experiment'])
    assemblies = df_sorted['Assembly'].unique()
    
    for asm_idx, raw_asm in enumerate(assemblies):
        asm_df = df_sorted[df_sorted['Assembly'] == raw_asm]
        assembly_name = raw_asm.replace('_', ' ').title()
        total_asm_rows = len(asm_df)
        
        # Add a full horizontal line between different assembly blocks
        if asm_idx > 0:
            latex_lines.append(r"\midrule")
            
        pipelines = ['Original', 'Proposed']
        asm_row_counter = 0
        
        for pipe_idx, pipeline in enumerate(pipelines):
            pipe_df = asm_df[asm_df['Pipeline'] == pipeline]
            total_pipe_rows = len(pipe_df)
            
            # Add a partial line between the Original and New pipeline blocks (skip the first pipeline block)
            if pipe_idx > 0:
                latex_lines.append(r"\cline{2-5}")
            
            for dist_idx, (_, row) in enumerate(pipe_df.iterrows()):
                dist = row['Experiment']
                failure = row['Failure Stage']
                swaps = str(row['Role Swaps'])
                
                # Print Assembly name only on the very first row of this assembly block
                if asm_row_counter == 0:
                    asm_col = f"\\multirow{{{total_asm_rows}}}{{*}}{{\\textbf{{{assembly_name}}}}}"
                else:
                    asm_col = ""
                    
                # Print Pipeline name only on the first row of each pipeline sub-block
                if dist_idx == 0:
                    pipe_col = f"\\multirow{{{total_pipe_rows}}}{{*}}{{{pipeline}}}"
                else:
                    pipe_col = ""
                    
                latex_lines.append(f"{asm_col} & {pipe_col} & {dist} & {failure} & {swaps} \\\\")
                asm_row_counter += 1
                
    latex_lines.append(r"\bottomrule")
    latex_lines.append(r"\end{tabular}")
    latex_lines.append(r"\caption{Distance Ablation Study Progression per Pipeline.}")
    latex_lines.append(r"\label{tab:distance_ablation_by_pipeline}")
    latex_lines.append(r"\end{table}")
    
    with open(latex_path, 'w') as f:
        f.write("\n".join(latex_lines))

def main():
    print("\n" + "="*55)
    print("   DISTANCE ABLATION FAILURE & SWAP ANALYZER")
    print("="*55)
    
    study_name = input("Enter a name for this run (e.g., 'distance_analysis'): ").strip()
    if not study_name: study_name = "distance_analysis"
        
    output_file = f"{study_name}_results.csv"
    latex_file = f"{study_name}_latex_table.tex"
    output_dir = "results/ablation_studies/distance_ablation"
    os.makedirs(output_dir, exist_ok=True)
    
    # HARDCODED EXPERIMENTS LIST (Modify your folders here)
    experiments = [
        {'folder': 'distance_10dx', 'label': '25 cm'},
        {'folder': 'distance_12dx', 'label': '30 cm'},
        {'folder': 'distance_16dx', 'label': '40 cm'}
    ]
    
    results = []
    
    print(f"\nAnalyzing logs and evaluating assemblies...")
    
    for exp in experiments:
        folder_raw = exp['folder']
        base_dir = os.path.join('logs', folder_raw) if not os.path.exists(folder_raw) and os.path.exists(os.path.join('logs', folder_raw)) else folder_raw
            
        if not os.path.exists(base_dir):
            print(f"Warning: '{base_dir}' does not exist. Skipping.")
            continue
            
        assemblies = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        
        for assembly in sorted(assemblies):
            assembly_path = os.path.join(base_dir, assembly)
            
            orig_path = os.path.join(assembly_path, 'original')
            orig_res = check_pipeline_status(orig_path)
            
            new_path = os.path.join(assembly_path, 'new')
            new_res = check_pipeline_status(new_path)
            
            results.append({
                'Experiment': exp['label'],
                'Assembly': assembly,
                'Pipeline': 'Original',
                **orig_res
            })
            
            results.append({
                'Experiment': exp['label'],
                'Assembly': assembly,
                'Pipeline': 'Proposed',
                **new_res
            })
            
    if not results:
        print("No results to display.")
        return
        
    df = pd.DataFrame(results)
    
    print("\n" + "="*80)
    print(f"RESULTS: {study_name.upper()}")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)

    csv_path = os.path.join(output_dir, output_file)
    df.to_csv(csv_path, index=False)
    print(f"\nCSV Results saved successfully to {csv_path}")
    
    latex_path = os.path.join(output_dir, latex_file)
    if os.path.isdir(latex_path):
        os.rmdir(latex_path)
        
    try:
        generate_grouped_latex(df, latex_path)
        print(f"\nGrouped LaTeX table saved successfully to {latex_path}")
    except Exception as e:
        print(f"Could not export grouped LaTeX table: {e}")

if __name__ == '__main__':
    main()