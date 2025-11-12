#!/bin/bash

# Script to download a Hugging Face model using the common toolkit script

# Define the base path for your notebook/project area
# This assumes this script (run_model_downloader.sh) is in VeritasLLM/scripts/
# and llm_toolkit is a sibling of VeritasLLM/
USER_BASE_PATH="/data/ebay-slc-h200/notebooks/zzhang12" # Your common base path



# Path to the universal download script
# DOWNLOAD_SCRIPT_PATH="${USER_BASE_PATH}/llm_toolkit/download_model.py"
DOWNLOAD_SCRIPT_PATH="${USER_BASE_PATH}/llm_toolkit/download_qwen_vl.py"

# Model you want to download mistralai/Mixtral-8x7B-Instruct-v0.1 deepseek-ai/DeepSeek-R1-0528  deepseek-ai/DeepSeek-R1-Distill-Llama-70B meta-llama/Llama-3.3-70B-Instruct Qwen/Qwen2.5-72B-Instruct  Qwen/Qwen2.5-VL-32B-Instruct
MODEL_TO_DOWNLOAD="Qwen/Qwen2.5-VL-32B-Instruct" # Example, change as needed

# Base directory where all your models will be cached/saved under model-specific subfolders
MODEL_CACHE_BASE_DIR="${USER_BASE_PATH}/model_cache"

# Optional: Your Hugging Face Token
HF_TOKEN="xxxxxxxx" 

echo "--- Preparing to download model: $MODEL_TO_DOWNLOAD ---"
echo "Download script: $DOWNLOAD_SCRIPT_PATH"
echo "Models will be saved under: $MODEL_CACHE_BASE_DIR"

if [ ! -f "$DOWNLOAD_SCRIPT_PATH" ]; then
    echo "ERROR: Download script not found at $DOWNLOAD_SCRIPT_PATH"
    exit 1
fi

# Construct the command
COMMAND="python3 \"$DOWNLOAD_SCRIPT_PATH\" \
    --model_id \"$MODEL_TO_DOWNLOAD\" \
    --cache_base_path \"$MODEL_CACHE_BASE_DIR\""

# Add token if it's set
if [ -n "$HF_TOKEN" ]; then
   COMMAND="$COMMAND --hf_token \"$HF_TOKEN\""
fi

echo "Executing: $COMMAND"
eval $COMMAND # Use eval to correctly execute the command string with quotes

if [ $? -eq 0 ]; then
    echo "Model download process initiated successfully (or model already existed)."
else
    echo "ERROR: Model download process failed."
fi