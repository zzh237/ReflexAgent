import argparse, os 

import torch
from data import get_data_fashion, create_temp_csv_for_eva, create_temp_dir_for_eva
from llm import generate_llm_output, get_llm
from utils import generate_prompts, transform_to_nested_aspect_rules_dict, save_dataframe_to_pickle
from vllm import SamplingParams
from vllm.sampling_params import GuidedDecodingParams
from datetime import datetime


def print_available_gpu_memory():
    """Print available and total GPU memory for all GPUs."""
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        for i in range(num_gpus):
            torch.cuda.set_device(i)
            free_mem, total_mem = torch.cuda.mem_get_info()
            print(f"[GPU {i}] Available memory: {free_mem / (1024 ** 3):.2f} GiB / {total_mem / (1024 ** 3):.2f} GiB")
    else:
        print("No CUDA-capable GPU detected.")


# def create_temp_csv_for_eva(temp_sub_dir, file_name, df):
#     file_path = os.path.join(temp_sub_dir, file_name)
#     df.to_csv(file_path)

# def create_temp_dir_for_eva(timestamp, namespace, model_name, data_type):
#     temp_base_dir = f"/data/{namespace}/notebooks/zzhang12/VeritasLLM/veritasllm/temp"
#     subfolder_name = f"{timestamp}_{model_name}"
#     temp_sub_dir = os.path.join(temp_base_dir, data_type)
#     temp_sub_dir_final = os.path.join(temp_sub_dir, subfolder_name)
#     os.makedirs(temp_sub_dir_final, exist_ok=True)
#     return temp_sub_dir_final



def main(args):
    print_available_gpu_memory()
    timestamp = args.timestamp
    # Data parameters
    CATEG_NAME = args.category_name
    SYSTEM_PROMPT_FILE_PATH = args.system_prompt_file_path
    USER_PROMPT_FILE_PATH = args.user_prompt_file_path
    DEBUG_MODE = args.debug_mode
    NAMESPACE = args.namespace
    DATA_TYPE = args.data_type
    INCLUDE_UMS_EXPS = args.include_ums_exps
    INCLUDE_SELLER_TAGS = args.include_seller_tags
    INCLUDE_DES = args.include_des


    # Model parameters
    MODEL_CACHE_PATH = args.model_cache_path
    TENSOR_PARALLEL_SIZE = args.tensor_parallel_size
    MODEL_NAME = args.model_name
    MAX_MODEL_LEN = args.max_model_len
    if MODEL_NAME.lower() == "phi-3-mini-4k-instruct":
        # print(f"[INFO] Detected {MODEL_NAME}, overriding max_model_len to 4096.")
        MAX_MODEL_LEN = 4096
    # if MODEL_NAME.lower() == "qwen2.5-72b-instruct":
        # print(f"[INFO] Detected {MODEL_NAME}, overriding max_model_len to 4096.")
        # MAX_MODEL_LEN = 3072

    ENABLE_PREFIX_CACHING = args.enable_prefix_caching
    TRUST_REMOTE_CODE = args.trust_remote_code
    DISABLE_LOG_STATS = args.disable_log_stats

    # Sampling parameters
    MAX_TOKENS = args.max_tokens
    TEMPERATURE = args.temperature

    # File paths
    RAW_DATA_FILE_PATH = args.raw_data_file_path
    ASPECTS_FILE_PATH = args.aspects_file_path
    OUTPUT_FILE_PATH = args.output_file_path

    # Get the data and aspects
    temp_dir = create_temp_dir_for_eva(timestamp, NAMESPACE, MODEL_NAME, DATA_TYPE)

    print("Loading data and aspects...")
    print(f"Raw data file path: {RAW_DATA_FILE_PATH}")
    print(f"Aspects file path: {ASPECTS_FILE_PATH}")
    data_df, aspects_df = get_data_fashion(RAW_DATA_FILE_PATH, ASPECTS_FILE_PATH)
    print(data_df.info(), aspects_df.info())
    print("DEBUG MODE", DEBUG_MODE)

    if DEBUG_MODE:
        # data_df = data_df.sample(1)
        # data_df = data_df.head(1000) 
        data_df = data_df.loc[data_df['ITEM_ID'] == 384250934553]
    # data_df = data_df.loc[data_df['CATEG_ID'] == 957]
    # print("categ_id is", data_df['CATEG_ID'].iloc[0])
    llm, tokenizer = get_llm(
        MODEL_CACHE_PATH,
        TENSOR_PARALLEL_SIZE,
        MAX_MODEL_LEN,
        ENABLE_PREFIX_CACHING,
        TRUST_REMOTE_CODE,
        DISABLE_LOG_STATS,
        namespace=NAMESPACE,
    )
    sampling_params = SamplingParams(max_tokens=MAX_TOKENS, temperature=TEMPERATURE,)

    # Get the user message for each row in the data
    data_df = generate_prompts(
        data_df,
        # category_name=CATEG_NAME,
        system_prompt_file_path=SYSTEM_PROMPT_FILE_PATH,
        user_prompt_file_path=USER_PROMPT_FILE_PATH,
        prompt_column_name="identify_prompt",
        tokenizer=tokenizer,
        step=0,
        previous_step_output_column=None,
        aspects_with_definitions=None,
        data_type = DATA_TYPE
    )
    create_temp_csv_for_eva(temp_dir, 'step0_prompt.csv', data_df)
    
    
    
    # Generate the LLM output for identifying the item
    data_df = generate_llm_output(
        data_df,
        sampling_params,
        llm,
        tokenizer,
        output_column_name="identify_raw_output",
        prompt_column_name="identify_prompt",
    )
    print(data_df.info())
    create_temp_csv_for_eva(temp_dir, 'step0_output.csv', data_df)
    # print(data_df.head(1))
    # Parse the LLM output after identifying the item
    data_df = generate_prompts(
        data_df,
        # category_name=CATEG_NAME,
        system_prompt_file_path=f"/data/{NAMESPACE}/notebooks/zzhang12/VeritasLLM/veritasllm/system_prompts/parse_json.txt",
        user_prompt_file_path=f"/data/{NAMESPACE}/notebooks/zzhang12/VeritasLLM/veritasllm/user_prompts/parse_json.txt",
        prompt_column_name="json_prompt",
        tokenizer=tokenizer,
        step=1,
        previous_step_output_column="identify_raw_output",
        aspects_with_definitions=None,
        data_type = DATA_TYPE
    )
    
    create_temp_csv_for_eva(temp_dir, 'step1_prompt.csv', data_df)
    data_df = generate_llm_output(
        data_df,
        sampling_params,
        llm,
        tokenizer,
        output_column_name="identify_json_output",
        prompt_column_name="json_prompt",
    )
    create_temp_csv_for_eva(temp_dir, 'step1_output.csv', data_df)
    # Final LLM call for generating the golden dataset
    
    aspect_definitions = transform_to_nested_aspect_rules_dict(aspects_df, category_name_col='CATEG_ID', include_ums_exps=INCLUDE_UMS_EXPS)
    # seller_aspects = transform_seller_aspects_dict(data_df)
    # print(aspect_definitions)
    if INCLUDE_UMS_EXPS == True:
        system_prompt_file_path = f"/data/{NAMESPACE}/notebooks/zzhang12/VeritasLLM/veritasllm/system_prompts/generate_gs_sup.txt"
        user_prompt_file_path = f"/data/{NAMESPACE}/notebooks/zzhang12/VeritasLLM/veritasllm/user_prompts/generate_gs_sup.txt"
    else:
        system_prompt_file_path = f"/data/{NAMESPACE}/notebooks/zzhang12/VeritasLLM/veritasllm/system_prompts/generate_gs.txt"
        user_prompt_file_path = f"/data/{NAMESPACE}/notebooks/zzhang12/VeritasLLM/veritasllm/user_prompts/generate_gs.txt"

    data_df = generate_prompts(
        data_df,
        # category_name=CATEG_NAME,
        system_prompt_file_path=system_prompt_file_path,
        user_prompt_file_path=user_prompt_file_path,
        prompt_column_name="generate_prompt",
        tokenizer=tokenizer,
        step=2,
        previous_step_output_column="identify_json_output",
        aspects_with_definitions=aspect_definitions,
        data_type = DATA_TYPE,
        include_ums_exps=INCLUDE_UMS_EXPS
    )
    create_temp_csv_for_eva(temp_dir, 'step2_prompt.csv', data_df)
    data_df = generate_llm_output(
        data_df,
        sampling_params,
        llm,
        tokenizer,
        output_column_name="generated_gs",
        prompt_column_name="generate_prompt",
    )
    create_temp_csv_for_eva(temp_dir, 'step2_output.csv', data_df)
    # Parse the final LLM output to JSON
    data_df = generate_prompts(
        data_df,
        category_name=CATEG_NAME,
        system_prompt_file_path=f"/data/{NAMESPACE}/notebooks/zzhang12/VeritasLLM/veritasllm/system_prompts/generate_gs_parse_json.txt",
        user_prompt_file_path=f"/data/{NAMESPACE}/notebooks/zzhang12/VeritasLLM/veritasllm/user_prompts/generate_gs_parse_json.txt",
        prompt_column_name="generated_gs_json_prompt",
        tokenizer=tokenizer,
        step=3,
        previous_step_output_column="generated_gs",
        aspects_with_definitions=None,
        data_type = DATA_TYPE
    )
    json_sampling_params = SamplingParams(
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        guided_decoding=GuidedDecodingParams(
            json={
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
            backend="outlines"
        ),
    )
    create_temp_csv_for_eva(temp_dir, 'step3_prompt.csv', data_df)
    data_df = generate_llm_output(
        data_df,
        json_sampling_params,
        llm,
        tokenizer,
        output_column_name="generated_gs_json_output",
        prompt_column_name="generated_gs_json_prompt",
        verify_json=True,
    )
    create_temp_csv_for_eva(temp_dir, 'step3_output.csv', data_df)
    data_df = data_df.drop(columns=["identify_prompt", "json_prompt", "generate_prompt", "generated_gs_json_prompt"]) 
    print(data_df.info())
    # print(data_df.head(1))
    # Save the DataFrame to a the Pickle file
    save_dataframe_to_pickle(data_df, OUTPUT_FILE_PATH)


def parse_args():
    parser = argparse.ArgumentParser(description="VeritasLLM Script")

    # Data parameters
    parser.add_argument(
        "--category_name", type=str, required=True, help="Category name"
    )
    parser.add_argument(
        "--raw_data_file_path",
        type=str,
        required=True,
        help="Path to the raw data file",
    )
    parser.add_argument(
        "--aspects_file_path",
        type=str,
        required=True,
        help="Path to the aspects file",
    )
    parser.add_argument(
        "--output_file_path",
        type=str,
        required=True,
        help="Path to the output file",
    )
    parser.add_argument(
        "--system_prompt_file_path",
        type=str,
        required=True,
        help="Path to the system prompt file",
    )
    parser.add_argument(
        "--user_prompt_file_path",
        type=str,
        required=True,
        help="Path to the user prompt file",
    )
    
    parser.add_argument(
        "--data_type", type=str, required=False, help="Data used to run, including: seller_tags, titles, descriptions, ums_values, multi_val"
    )
    
    parser.add_argument(
        "--include_ums_exps",
        action="store_true",
        help="Include UMS example rows in the generation process (default: False)"
    )

    parser.add_argument(
        "--include_seller_tags",
        action="store_true",
        help="Include seller-provided tags as input context (default: False)"
    )

    parser.add_argument(
        "--include_des",
        action="store_true",
        help="Include descriptions as part of the prompt (default: False)"
    )

    # Model parameters
    parser.add_argument(
        "--model_cache_path",
        type=str,
        default="/data/ebay-lvs-a100/notebooks/rishajain/model_cache/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b/",
        help="Path to the model cache",
    )
    parser.add_argument(
        "--max_tokens", type=int, default=4096, help="Maximum number of tokens"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="Temperature for sampling"
    )
    parser.add_argument(
        "--tensor_parallel_size", type=int, default=2, help="Tensor parallel size"
    )
    parser.add_argument(
        "--max_model_len", type=int, default=7 * 1024, help="Maximum model length"
    )
    parser.add_argument(
        "--enable_prefix_caching", type=bool, default=True, help="Enable prefix caching"
    )
    parser.add_argument(
        "--trust_remote_code", type=bool, default=True, help="Trust remote code"
    )
    parser.add_argument(
        "--disable_log_stats", type=bool, default=True, help="Disable log stats"
    )
    parser.add_argument(
        "--timestamp", type=str, required=False, help="Timestamp string passed from the shell script"
    )
    
    
    parser.add_argument(
        "--debug_mode",
        dest="debug_mode",
        action="store_true",
        help="Enable debug mode"
    )
    parser.add_argument(
        "--no-debug_mode",
        dest="debug_mode",
        action="store_false",
        help="Disable debug mode"
    )
    parser.set_defaults(debug_mode=False)

    parser.add_argument(
        "--model_name", type=str, default="Llama-3.3-70B-Instruct", help="Model name"
    )
    parser.add_argument(
        "--namespace",
        required=True,
        type=str,
        help="eBay Namespace",
    )
    return parser.parse_args()


if __name__ == "__main__":
    print_available_gpu_memory()
    args = parse_args()
    main(args)
