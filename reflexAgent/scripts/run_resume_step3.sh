#!/bin/bash

# Script to resume VeritasLLM processing from step 3

# --- Configuration ---
# This should be the timestamp of the main.py run you want to resume
# Example: TARGET_TIMESTAMP="20250609_020831"
# It's better to pass this as an argument to the script for flexibility
if [ -z "$1" ]; then
  echo "Usage: $0 <timestamp_of_run_to_resume>"
  echo "Example: $0 20250609_020831"
  exit 1
fi
TARGET_TIMESTAMP="$1"

# Define paths using absolute references relative to this script's location
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_PATH="$(cd "$SCRIPT_DIR/.." && pwd)" # This is VeritasLLM/

# Define other parameters that were used by the original main.py run
# These should match what you used in your original run.sh or command
# Some can be kept as defaults if your parse_args_resume in Python has them.
CATEGORY_NAME_ORIGINAL="fashion" # From your original run.sh
NAMESPACE_ORIGINAL="ebay-lvs-a100"  # From your original run.sh
MODEL_CACHE_PATH_ORIGINAL="/data/ebay-lvs-a100/notebooks/rishajain/model_cache/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b/"
# Output file path for the FINAL result (as defined in original run.sh)
FINAL_OUTPUT_FILE_PATH_ORIGINAL="$BASE_PATH/generated_data/exp_1/FASHION_1_Llama-3.3-70B-Instruct_titles.pickle" 
# You might want to make the output path more dynamic or an argument if it changes per run

# For step 3 (JSON generation), you might want specific max_tokens.
# The Python script's argparse has a default of 512 for --max_tokens.
# If you want to override it from here, add --max_tokens to the python3 command below.
# MAX_TOKENS_FOR_STEP3=512 

# --- Sanity Checks ---
echo "Resuming script for timestamp: $TARGET_TIMESTAMP"
echo "Project Root: $BASE_PATH"

PYTHON_RESUME_SCRIPT="$BASE_PATH/main_resume_step3.py"
if [ ! -f "$PYTHON_RESUME_SCRIPT" ]; then
    echo "ERROR: Resume Python script not found at $PYTHON_RESUME_SCRIPT"
    exit 1
fi

TEMP_DIR_TO_CHECK="$BASE_PATH/temp/$TARGET_TIMESTAMP"
STEP3_PROMPT_FILE_TO_CHECK="$TEMP_DIR_TO_CHECK/step3_prompt.csv"
if [ ! -f "$STEP3_PROMPT_FILE_TO_CHECK" ]; then
    echo "ERROR: Expected 'step3_prompt.csv' not found in $TEMP_DIR_TO_CHECK"
    echo "Cannot resume. Please ensure the previous run generated this file."
    exit 1
fi

# --- Create Log Directory for this Resume Script ---
LOGS_BASE_DIR_RESUME="$BASE_PATH/logs"
LOGS_RESUME_DIR="$LOGS_BASE_DIR_RESUME/resume_runs" # A dedicated subdir for resume logs
mkdir -p "$LOGS_RESUME_DIR"

RESUME_LOG_FILE="$LOGS_RESUME_DIR/resume_step3_${TARGET_TIMESTAMP}_$(date +%Y%m%d_%H%M%S).log"
echo "Resume logs will be saved to: $RESUME_LOG_FILE"

# --- Run the Python Resume Script ---
# Using nohup and & to run in background, redirecting output to log file
nohup python3 "$PYTHON_RESUME_SCRIPT" \
    --timestamp "$TARGET_TIMESTAMP" \
    --base_path "$BASE_PATH" \
    --output_file_path "$FINAL_OUTPUT_FILE_PATH_ORIGINAL" \
    --model_cache_path "$MODEL_CACHE_PATH_ORIGINAL" \
    --namespace "$NAMESPACE_ORIGINAL" \
    --max_tokens 4096 \
    --debug_mode \
    > "$RESUME_LOG_FILE" 2>&1 &
    # Add other necessary args like --tensor_parallel_size, --max_model_len etc. if they differ from Python defaults
    # For example:
    # --tensor_parallel_size 2 \
    # --max_model_len 7168 \
    # --no-debug_mode # If you want to run on all data in the loaded step3_prompt.csv

echo "Resume process started in background with PID: $!"
echo "You can monitor the logs with: tail -f $RESUME_LOG_FILE"
echo "Final output will be at: $FINAL_OUTPUT_FILE_PATH_ORIGINAL (if successful)"