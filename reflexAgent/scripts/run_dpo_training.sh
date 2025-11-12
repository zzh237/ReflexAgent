#!/bin/bash

# Script to run DPO fine-tuning for VeritasLLM

# --- Configuration ---
# Timestamp of the main.py run that generated the temp data (including step3_output.csv)
# This timestamp will be used by create_dpo_preference_dataset.py to find its input
# and by train_dpo_llm.py to find the preference dataset and structure log output.
# if [ -z "$1" ]; then
#   echo "Usage: $0 <main_run_timestamp_for_preference_data>"
#   echo "Example: $0 20250609_020831" # Timestamp from the main.py run
#   exit 1
# fi
# MAIN_RUN_TIMESTAMP="$1"

echo ""
echo ">>> 开始环境侦察..."
echo "------------------------------------"

# 1. 打印当前激活的 Conda 环境名称
# 如果没有激活任何Conda环境，这可能会打印 "None" 或为空
echo "当前 Conda 环境 (CONDA_DEFAULT_ENV): $CONDA_DEFAULT_ENV"

# 2. 打印正在使用的 python 解释器的绝对路径
# `which python3` 会告诉你，当系统执行 `python3` 命令时，它用的是哪个文件
echo "使用的 Python 解释器路径 (which python3): $(which python3)"

echo "PYTHONPATH为: $PYTHONPATH" # 调试时可以看看这个路径对不对
echo "--- LD_LIBRARY_PATH ---"
echo $LD_LIBRARY_PATH


echo "正在检查 Python 运行时链接的 GLIBCXX 版本..."
python3 -c 'import os; print(os.popen("strings /usr/lib64/libstdc++.so.6 | grep GLIBCXX").read())'

# 3. 打印 Conda 环境列表，星号(*)会标记出当前激活的环境
echo "所有可用的 Conda 环境列表 (conda info --envs):"
conda info --envs
echo "------------------------------------"
echo ">>> 环境侦察结束。"
echo ""
# ====

MAIN_RUN_TIMESTAMP="20250613_165003"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MODEL_NAME="Qwen2.5-72B-Instruct"
# Parameters for logging structure (mirroring your run.sh for main.py)
CATEGORY_NAME_FOR_LOG="fashion" # Or make this an argument
DATA_TYPE_FOR_LOG="seller_tags"   # Specific data type for DPO logs

DPO_DATA_DIR="$BASE_PATH/temp/$DATA_TYPE_FOR_LOG/$MAIN_RUN_TIMESTAMP_$MODEL_NAME/dpo"
NAME_SPACE="ebay-slc-h200"
MODEL_CACHE_PATH_ORIGINAL="/data/$NAME_SPACE/notebooks/zzhang12/model_cache/Qwen--Qwen2.5-72B-Instruct"

# Define paths using absolute references relative to this script's location
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)" # This is veritasllm/scripts/
BASE_PATH="$(cd "$SCRIPT_DIR/.." && pwd)"   # This is veritasllm/
USER_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"







DPO_TRAIN_LOG_DIR="$BASE_PATH/logs/$CATEGORY_NAME_FOR_LOG/dpo"
mkdir -p "$DPO_TRAIN_LOG_DIR"
DPO_TRAIN_LOG_FILE="${DPO_TRAIN_LOG_DIR}/${CATEGORY_NAME_FOR_LOG}_${DATA_TYPE_FOR_LOG}_${MODEL_NAME}_${MAIN_RUN_TIMESTAMP}_${TIMESTAMP}.log"

# --- Step 1: Create DPO Preference Dataset ---
# Path to the script that generates the preference data
# PREPARE_PREF_SCRIPT="$BASE_PATH/dpo/create_dpo_preference_dataset.py"
# PREF_DATA_LOG_DIR="$BASE_PATH/logs/$CATEGORY_NAME_FOR_LOG/preference_generation/$MAIN_RUN_TIMESTAMP"
# mkdir -p "$PREF_DATA_LOG_DIR"
# PREF_DATA_LOG_FILE="$PREF_DATA_LOG_DIR/create_preference_data_$(date +%Y%m%d_%H%M%S).log"
# PREF_DATA_LOG_FILE="$DPO_TRAIN_LOG_DIR/data_$(date +%Y%m%d_%H%M%S).log"

# echo "--- Running Step 1: Creating DPO Preference Dataset ---"
# echo "Logs for preference data generation will be in: $PREF_DATA_LOG_FILE"

# nohup python3 "$PREPARE_PREF_SCRIPT" \
#     --base_path "$BASE_PATH" \
#     --timestamp "$MAIN_RUN_TIMESTAMP" > "$PREF_DATA_LOG_FILE" 2>&1 &

# Wait for the preference data script to finish, or check its PID
# For simplicity here, we'll assume it runs reasonably fast or you manage it.
# In a robust pipeline, you'd wait for its completion.
# For now, let's add a small sleep and then proceed, assuming it will finish.
# Or, run it in foreground for this combined script:
# echo "Running preference data generation script in foreground..."
# python3 "$PREPARE_PREF_SCRIPT" \
#     --base_path "$BASE_PATH" \
#     --timestamp "$MAIN_RUN_TIMESTAMP" # Running in foreground
# PREF_SCRIPT_EXIT_CODE=$?
# if [ $PREF_SCRIPT_EXIT_CODE -ne 0 ]; then
#     echo "ERROR: create_dpo_preference_dataset.py failed with exit code $PREF_SCRIPT_EXIT_CODE."
#     echo "See logs at $PREF_DATA_LOG_FILE"
#     exit $PREF_SCRIPT_EXIT_CODE
# fi
# echo "Preference data generation script completed."


# --- Step 2: Run DPO Fine-tuning ---
# Path to the DPO training script
DPO_TRAIN_SCRIPT="$BASE_PATH/dpo/train_dpo_llm.py"

# Log directory for DPO training (will be created within train_dpo_llm.py based on args)
# The train_dpo_llm.py script itself will create the final log file inside a timestamped subdir.

echo -e "\n--- Running Step 2: DPO Fine-tuning ---"

DPO_OUTPUT_MODEL_BASE_DIR="$USER_ROOT/model_cache/dpo_finetuned_models"

# These arguments will be parsed by train_dpo_llm.py's argparse
# Adjust dpo_max_steps, dpo_learning_rate etc. as needed for actual training
nohup python3 "$DPO_TRAIN_SCRIPT" \
    --base_path "$BASE_PATH" \
    --input_timestamp "$MAIN_RUN_TIMESTAMP" \
    --model_name "$MODEL_NAME" \
    --category_name_for_log "$CATEGORY_NAME_FOR_LOG" \
    --data_type_for_log "$DATA_TYPE_FOR_LOG" \
    --policy_model_path "$MODEL_CACHE_PATH_ORIGINAL" \
    --dpo_output_model_base_dir "$DPO_OUTPUT_MODEL_BASE_DIR" \
    --lora_r 16 \
    --lora_alpha 32 \
    --dpo_beta 0.1 \
    --dpo_batch_size 1 \
    --dpo_grad_acc_steps 4 \
    --dpo_learning_rate 5e-6 \
    --dpo_max_steps 100 \
    --report_to "tensorboard" \
    --bf16_training \
    --merge_and_save_full_model \
    --timestamp "$TIMESTAMP" \
    > "$DPO_TRAIN_LOG_FILE" 2>&1 &
    # The actual log file name will be more specific, created inside train_dpo_llm.py

DPO_PID=$!
echo "DPO training process started in background with PID: $DPO_PID"
echo "DPO training logs will be structured under: $DPO_TRAIN_LOG_DIR"
echo "You can monitor a specific DPO log with: tail -f $DPO_TRAIN_LOG_FILE"
echo "run_dpo_training.sh finished initiating DPO training."