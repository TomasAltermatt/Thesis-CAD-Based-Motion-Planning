import os
import subprocess
import sys

def main():
    # The prefix of your experiments and how many there are
    prefix = "manip_ablation_"
    num_runs = 5

    # The analysis script to execute
    script_to_run = "result_scripts/analyze_insertion_kinematics.py"

    if not os.path.exists(script_to_run):
        print(f"[!] Error: {script_to_run} not found in current directory.")
        return

    print("=========================================================")
    print("      STARTING BATCH KINEMATICS EXTRACTION               ")
    print("=========================================================")

    for i in range(1, num_runs + 1):
        exp_name = f"{prefix}{i}"
        print(f"\n---> Extracting Kinematics for Experiment: {exp_name}")
        
        try:
            # This is exactly equivalent to running: 
            # python analyze_insertion_kinematics.py manip_ablation_1
            subprocess.run([sys.executable, script_to_run, exp_name], check=True)
        except subprocess.CalledProcessError as e:
            print(f"[!] Error processing {exp_name}. Exit code: {e.returncode}")
            sys.exit(1)

    print("\n=========================================================")
    print("      ALL KINEMATICS EXTRACTED SUCCESSFULLY!             ")
    print("=========================================================")
    print("You can now safely run your table and plotting script.")

if __name__ == '__main__':
    main()