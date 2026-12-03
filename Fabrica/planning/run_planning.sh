#!/bin/bash

EXP_NAME=$1
ASSEMBLY=$2
SETUP=${3:-panda}
ASSEMBLY_DIR=${4:-fabrica}

# Extract the run index number from EXP_NAME (e.g., "manip_ablation_3" -> 3)
RUN_IDX=$(echo "$EXP_NAME" | grep -o '[0-9]*$')
SEED=${RUN_IDX:-0} # Fallback to 0 if no number is found

ARM=""
GRIPPER=""
FT_SENSOR=""

if [ "$SETUP" == "panda" ]; then
  ARM="panda"
  GRIPPER="panda"
  FT_SENSOR="none"
elif [ "$SETUP" == "panda-robotiq" ]; then
  ARM="panda"
  GRIPPER="robotiq-140"
  FT_SENSOR="none"
elif [ "$SETUP" == "xarm7" ]; then
  ARM="xarm7"
  GRIPPER="robotiq-140"
  FT_SENSOR="move"
elif [ "$SETUP" == "ur5e" ]; then
  ARM="ur5e"
  GRIPPER="robotiq-85"
  FT_SENSOR="none"
# --- ADD YUMI HERE ---
elif [ "$SETUP" == "yumi" ]; then
  ARM="yumi"
  GRIPPER="panda" # <--- CHANGED FROM 85
  FT_SENSOR="none"
# ---------------------
else
  echo "Error: Unsupported SETUP value '$SETUP'. Please use 'panda', 'xarm7', 'ur5e', or 'yumi'."
  exit 1
fi

export OMP_NUM_THREADS=1

# echo "Running precedence and path planning with seed $SEED..."
# python planning/run_preced_plan.py --assembly-dir assets/$ASSEMBLY_DIR/$ASSEMBLY --log-dir logs/$EXP_NAME/$ASSEMBLY/new --num-proc 12 --arm $ARM

# echo "Running grasp and arm IK generation with seed $SEED..."
# python planning/run_grasp_arm_gen.py --assembly-dir assets/$ASSEMBLY_DIR/$ASSEMBLY --log-dir logs/$EXP_NAME/$ASSEMBLY/new --num-proc 50 --max-n-grasp 140 --arm $ARM --gripper $GRIPPER --ft-sensor $FT_SENSOR --disable-cython --seed $SEED

# echo "Running sequence planning..."
# python planning/run_seq_plan.py --assembly-dir assets/$ASSEMBLY_DIR/$ASSEMBLY --log-dir logs/$EXP_NAME/$ASSEMBLY/new --plot

# echo "Running sequence optimization..."
# python planning/run_seq_opt.py --log-dir logs/$EXP_NAME/$ASSEMBLY/new --plot

# echo "Running fixture generation with seed $SEED..."
# python planning/run_fixture_gen.py --assembly-dir assets/$ASSEMBLY_DIR/$ASSEMBLY --log-dir logs/$EXP_NAME/$ASSEMBLY/new --optimized --seed $SEED

echo "Running complete motion planning with seed $SEED..."
python planning/run_motion_plan.py --assembly-dir assets/$ASSEMBLY_DIR/$ASSEMBLY --log-dir logs/$EXP_NAME/$ASSEMBLY/new --optimized --seed $SEED

echo "Done."
