#!/bin/bash

# Get the absolute path to the directory where this script (run1.sh) is located
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Navigate up one level to the 'VeritasLLM' project root from 'scripts' directory
BASE_PATH="$(cd "$SCRIPT_DIR/.." && pwd)"

# Define the timestamp for which you want to process data
# You can make this an argument to the script later if needed
# For now, hardcoding the example timestamp you provided.
# IMPORTANT: Ensure this timestamp directory exists under 
# BASE_PATH/veritasllm/temp/
TARGET_TIMESTAMP="20250609_020831" 

echo "Project root (calculated from run1.sh): $BASE_PATH"
echo "Target timestamp for processing: $TARGET_TIMESTAMP"

# Construct the path to the Python script to be executed
# It's inside the 'veritasllm' package, then 'dpo' subdirectory
PYTHON_SCRIPT_TO_RUN="$BASE_PATH/dpo/create_dpo_preference_dataset.py"

# Check if the Python script exists
if [ ! -f "$PYTHON_SCRIPT_TO_RUN" ]; then
    echo "ERROR: Python script not found at $PYTHON_SCRIPT_TO_RUN"
    exit 1
fi

# Run the Python DPO preference data generation script
echo "Running DPO preference data generation script..."
python3 "$PYTHON_SCRIPT_TO_RUN" \
    --base_path "$BASE_PATH" \
    --timestamp "$TARGET_TIMESTAMP"

# Check the exit status of the Python script
if [ $? -eq 0 ]; then
    echo "DPO preference data generation script completed successfully."
else
    echo "ERROR: DPO preference data generation script failed. Check logs or output above."
    exit 1 # Exit with an error code if Python script failed
fi

echo "run1.sh finished."