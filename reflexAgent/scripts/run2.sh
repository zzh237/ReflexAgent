#!/bin/bash
CATEGORY_NAME="FASHION"  #FASHION SNEAKER
NAME_SURFIX="" # SNEAKERS WILL BE _1500y or _1500n
# Define paths (adjust USER_BASE_PATH and relative paths if needed)
BASE_PATH="$(cd "$(dirname "$0")/.." && pwd)" # Path to VeritasLLM project root
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"  # "/data/ebay-lvs-a100/notebooks/zzhang12" Your common base path
NAMESPACE="ebay-slc-h200"

# Data files (assuming they are inside $BASE_PATH/veritasllm/data/) using $BASE_PATH/veritasllm/notebooks/read_in_data.ipynb to prepare data
RAW_DATA_FILE_PATH="$BASE_PATH/data/SAMP_ITEM_${CATEGORY_NAME}_CATG_TAG_DESC_SPEC_3_decoded_lt5000${NAME_SURFIX}_sample200.csv" 
ASPECTS_FILE_PATH="$BASE_PATH/data/FASHION_CATG_FINAL3.csv"

# Prompt file path
SYSTEM_PROMPT_FILE_PATH="$BASE_PATH/system_prompts/identify_item.txt"
USER_PROMPT_FILE_PATH="$BASE_PATH/user_prompts/identify_item.txt"

# testing for different information given
INCLUDE_SELLER_TAGS=true
INCLUDE_UMS_EXPS=true
INCLUDE_UMS_DEF=true
INCLUDE_DES=true
INCLUDE_IMAGES=true  
TRUST_REMOTE_CODE=false

# DATA_TYPE
DATA_TYPE=""
[ "$INCLUDE_SELLER_TAGS" = true ] && DATA_TYPE+="_seller_tags"
[ "$INCLUDE_UMS_DEF" = true ] && DATA_TYPE+="_ums_def"
[ "$INCLUDE_UMS_EXPS" = true ] && DATA_TYPE+="_ums_exps"
[ "$INCLUDE_DES" = true ] && DATA_TYPE+="_des"
[ "$INCLUDE_IMAGES" = true ] && DATA_TYPE+="_images"

if [ -z "$DATA_TYPE" ]; then
    DATA_TYPE="base"
else
    # take out the _
    DATA_TYPE="${DATA_TYPE#_}"
fi

# Python flag 
EXTRA_FLAGS=""
[ "$INCLUDE_SELLER_TAGS" = true ] && EXTRA_FLAGS+=" --include_seller_tags"
[ "$INCLUDE_UMS_DEF" = true ] && EXTRA_FLAGS+=" --include_ums_def"
[ "$INCLUDE_UMS_EXPS" = true ] && EXTRA_FLAGS+=" --include_ums_exps"
[ "$INCLUDE_DES" = true ] && EXTRA_FLAGS+=" --include_des"
[ "$INCLUDE_IMAGES" = true ] && EXTRA_FLAGS+=" --include_images"
[ "$TRUST_REMOTE_CODE" = true ] && EXTRA_FLAGS+=" --trust_remote_code"


if [ "$INCLUDE_IMAGES" = true ]; then
    MODEL_NAME="Qwen2.5-VL-32B-Instruct"
    MODEL_CACHE_PATH="/data/$NAMESPACE/notebooks/zzhang12/model_cache/Qwen--Qwen2.5-VL-32B-Instruct"
else
    MODEL_NAME="Llama-3.3-70B-Instruct"    #Used for logging and output filenames  Qwen2.5-VL-32B-Instruct Llama-3.3-70B-Instruct
    MODEL_CACHE_PATH="/data/$NAMESPACE/notebooks/zzhang12/model_cache/meta-llama--Llama-3.3-70B-Instruct"
fi


# Output configuration
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="$BASE_PATH/generated_data/self_refine"
mkdir -p "$OUTPUT_DIR"
OUTPUT_PICKLE_FILE="$OUTPUT_DIR/${CATEGORY_NAME}_${MODEL_NAME}_${DATA_TYPE}${NAME_SURFIX}.pickle"

# Log configuration
LOGS_DIR="$BASE_PATH/logs/$CATEGORY_NAME/self_refine/${DATA_TYPE}"
mkdir -p "$LOGS_DIR"
LOG_FILE="$LOGS_DIR/${CATEGORY_NAME}_${DATA_TYPE}_${MODEL_NAME}_${TIMESTAMP}.log"

# Self-Refine parameters
MAX_REFINE_ATTEMPTS=1
FEEDBACK_TEMP=0.0
REFINE_TEMP=0.0
DEBUG_FLAG="--debug_mode --debug_sample_size 1 --debug_chunk_index 1" # Uncomment for debugging
# DEBUG_FLAG="" # Comment out or leave empty for full run

echo "--- Self-Refine Script Execution ---"
echo "Model: $MODEL_NAME"
echo "Raw Data: $RAW_DATA_FILE_PATH"
echo "Aspects Data: $ASPECTS_FILE_PATH"
echo "Output Pickle: $OUTPUT_PICKLE_FILE"
echo "Log File: $LOG_FILE"
echo "Max Refine Attempts: $MAX_REFINE_ATTEMPTS"
echo "Debug: ${DEBUG_FLAG:-"Disabled"}"
echo "------------------------------------"

# Path to the main self-refine Python script
SELF_REFINE_PYTHON_SCRIPT="$BASE_PATH/main_self_refine.py" # Adjust if different

nohup python3 "$SELF_REFINE_PYTHON_SCRIPT" \
    --base_path "$BASE_PATH" \
    --raw_data_file_path "$RAW_DATA_FILE_PATH" \
    --aspects_file_path "$ASPECTS_FILE_PATH" \
    --output_file_path "$OUTPUT_PICKLE_FILE" \
    --system_prompt_file_path "$SYSTEM_PROMPT_FILE_PATH" \
    --user_prompt_file_path "$USER_PROMPT_FILE_PATH" \
    --model_cache_path "$MODEL_CACHE_PATH" \
    --category_name "$CATEGORY_NAME" \
    --data_type "$DATA_TYPE" \
    --model_name "$MODEL_NAME" \
    --tensor_parallel_size 2 \
    --max_model_len 8192 \
    --namespace "$NAMESPACE" \
    --timestamp "$TIMESTAMP" \
    --max_refine_attempts $MAX_REFINE_ATTEMPTS \
    --feedback_temperature $FEEDBACK_TEMP \
    --refine_temperature $REFINE_TEMP \
    $DEBUG_FLAG \
    $EXTRA_FLAGS \
    > "$LOG_FILE" 2>&1 &

echo "Self-Refine process started in background (PID: $!)."
echo "Monitor logs with: tail -f $LOG_FILE"

# --trust_remote_code \