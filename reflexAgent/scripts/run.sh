#!/bin/bash

# Define the variables
CATEGORY_NAME="SNEAKER"    # SNEAKER  fashion
# Define paths using absolute references
BASE_PATH="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NAMESPACE="ebay-slc-h200"

# Print directory information for debugging
echo "BASE_PATH: $BASE_PATH"
echo "PROJECT_ROOT: $PROJECT_ROOT"

SYSTEM_PROMPT_FILE_PATH="$BASE_PATH/system_prompts/identify_item.txt"
USER_PROMPT_FILE_PATH="$BASE_PATH/user_prompts/identify_item.txt"

# testing for different information given
INCLUDE_SELLER_TAGS=true
INCLUDE_UMS_EXPS=false
INCLUDE_DES=false

# DATA_TYPE
DATA_TYPE=""
[ "$INCLUDE_SELLER_TAGS" = true ] && DATA_TYPE+="_seller_tags"
[ "$INCLUDE_UMS_EXPS" = true ] && DATA_TYPE+="_ums_exps"
[ "$INCLUDE_DES" = true ] && DATA_TYPE+="_des"

# base means title, category name, ums definition only, no others
if [ -z "$DATA_TYPE" ]; then
    DATA_TYPE="base"
else
    # take out the _
    DATA_TYPE="${DATA_TYPE#_}"
fi

# Python flag 
EXTRA_FLAGS=""
[ "$INCLUDE_SELLER_TAGS" = true ] && EXTRA_FLAGS+=" --include_seller_tags"
[ "$INCLUDE_UMS_EXPS" = true ] && EXTRA_FLAGS+=" --include_ums_exps"
[ "$INCLUDE_DES" = true ] && EXTRA_FLAGS+=" --include_des"

# Using PROJECT_ROOT to point to the top-level data directory
RAW_DATA_FILE_PATH="$BASE_PATH/data/SAMP_ITEM_${CATEGORY_NAME}_CATG_TAG_DESC_SPEC_1_decoded.csv"
ASPECTS_FILE_PATH="$BASE_PATH/data/FASHION_CATG_FINAL.csv"
# Qwen2.5-72B-Instruct  DeepSeek-R1-0528  Mixtral-8x7B-Instruct-v0.1
OUTPUT_FILE_PATH="$BASE_PATH/generated_data/exp_1/FASHION_1_Llama-3.3-70B-Instruct_$DATA_TYPE.pickle"
# OUTPUT_FILE_PATH="$BASE_PATH/generated_data/exp_1/FASHION_1sample_Phi-3-mini-4k-instruct_seller_tags.pickle"

# Extract model name from output file path if possible
MODEL_NAME="unknown"
if [[ "$OUTPUT_FILE_PATH" =~ ([A-Za-z0-9\.\-]+)_${DATA_TYPE}\.pickle$ ]]; then
    MODEL_NAME="${BASH_REMATCH[1]}"
fi

# Model path meta-llama--Llama-3.3-70B-Instruct  mistralai--Mixtral-8x7B-Instruct-v0.1"
MODEL_CACHE_PATH="/data/$NAMESPACE/notebooks/zzhang12/model_cache/meta-llama--Llama-3.3-70B-Instruct"
# MODEL_CACHE_PATH="/data/$NAMESPACE/notebooks/rishajain/model_cache/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b/"

# Print file paths
echo "System prompt path: $SYSTEM_PROMPT_FILE_PATH"
echo "User prompt path: $USER_PROMPT_FILE_PATH"
echo "Raw data file path: $RAW_DATA_FILE_PATH"
echo "Aspects file path: $ASPECTS_FILE_PATH"
echo "Output file path: $OUTPUT_FILE_PATH"

# Check if files exist
for file_path in "$SYSTEM_PROMPT_FILE_PATH" "$USER_PROMPT_FILE_PATH" "$RAW_DATA_FILE_PATH" "$ASPECTS_FILE_PATH"; do
    if [ ! -f "$file_path" ]; then
        echo "ERROR: File does not exist: $file_path"
        exit 1
    fi
done

# Create output directory if it doesn't exist
mkdir -p "$(dirname "$OUTPUT_FILE_PATH")"

# Determine the data type (titles, descriptions, etc.) based on the raw data file path
# if [[ "$RAW_DATA_FILE_PATH" == *"/titles/"* ]]; then
#     DATA_TYPE="titles"
# elif [[ "$RAW_DATA_FILE_PATH" == *"/descriptions/"* ]]; then
#     DATA_TYPE="descriptions"
# elif [[ "$RAW_DATA_FILE_PATH" == *"/horizontal/"* ]]; then
#     DATA_TYPE="horizontal"
# else
#     DATA_TYPE="other"
# fi




# Create organized logs directory structure
LOGS_BASE_DIR="$BASE_PATH/logs"
LOGS_CATEGORY_DIR="$LOGS_BASE_DIR/$CATEGORY_NAME"
LOGS_DATA_TYPE_DIR="$LOGS_CATEGORY_DIR/$DATA_TYPE"
mkdir -p "$LOGS_DATA_TYPE_DIR"

# Create timestamped log file
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOGS_DATA_TYPE_DIR/${CATEGORY_NAME}_${DATA_TYPE}_${MODEL_NAME}_${TIMESTAMP}.log"

# Include ums examples


echo "Log directory structure:"
echo "- Category: $CATEGORY_NAME"
echo "- Data type: $DATA_TYPE"
echo "- Model: $MODEL_NAME"
echo "- Timestamp: $TIMESTAMP"
echo "Logs will be saved to: $LOG_FILE"

# Run the Python script with arguments in the background and redirect output to log file
nohup python3 "$BASE_PATH/main.py" --category_name "$CATEGORY_NAME" \
                            --raw_data_file_path "$RAW_DATA_FILE_PATH" \
                            --aspects_file_path "$ASPECTS_FILE_PATH" \
                            --output_file_path "$OUTPUT_FILE_PATH" \
                            --system_prompt_file_path "$SYSTEM_PROMPT_FILE_PATH" \
                            --model_cache_path "$MODEL_CACHE_PATH" \
                            --user_prompt_file_path "$USER_PROMPT_FILE_PATH" \
                            --debug_mode \
                            --data_type "$DATA_TYPE" \
                            --model_name "$MODEL_NAME" \
                            --namespace "$NAMESPACE" \
                            --timestamp "$TIMESTAMP" \
                            $EXTRA_FLAGS > "$LOG_FILE" 2>&1 &
                            

echo "Process started in background with PID: $!"
echo "You can monitor the logs with: tail -f $LOG_FILE"

# Print log location information
echo ""
echo "Log organization:"
echo "├── logs/"
echo "│   └── $CATEGORY_NAME/     (Category folder)"
echo "│       └── $DATA_TYPE/     (Data type folder)"
echo "│           └── ${CATEGORY_NAME}_${DATA_TYPE}_${MODEL_NAME}_${TIMESTAMP}.log"
echo ""

