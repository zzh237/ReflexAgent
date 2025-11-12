# veritasllm/main_self_refine.py
import argparse
import os
import torch
# import pandas as pd
import json # For parsing JSON strings
from data import get_data_fashion, create_temp_csv_for_eva, create_temp_dir_for_eva, create_self_refine_temp_dir, CORE_ASPECTS_LIST # From your existing data.py
from eval import pre_calculate_scores_from_source_json
from llm import generate_llm_output, get_llm 
from utils import ( # Assuming utils.py contains these
    generate_prompts,
    transform_to_nested_aspect_rules_dict,
    save_dataframe_to_pickle,
    calculate_total_possible_score,
    generate_self_refine_prompt,
    parse_and_restructure_source_json, convert_simple_json_to_list_format,
    extract_reasoning_steps 
)
from prompt import load_prompt_from_file # Assuming this exists
from vllm import SamplingParams # From your existing setup
from vllm.sampling_params import GuidedDecodingParams # Only if refine step needs guided JSON
from datetime import datetime
from utils import logger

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


def run_initial_generation_step(df, args_dict, llm, tokenizer, aspect_definitions_full, temp_dir, DATA_TYPE):
    """
    Runs the initial generation (your existing Step 0 to Step 3)
    to get 'generated_gs_json_output'.
    This function would encapsulate the logic from your existing main.py for these steps.
    For simplicity, this is a placeholder. You'll need to integrate your actual multi-step logic.
    It should return the DataFrame with an 'initial_generated_gs_json_output' column.
    """
    logger.info("Running initial generation (VeritasLLM Steps 0-3)...")

    # --- Placeholder for your existing 4-step generation ---
    # Step 0: Identify
    prompt_col_0 = "identify_prompt"
    output_col_0 = "identify_raw_output"

    df = generate_prompts(
        df.copy(), 
        system_prompt_file_path=args_dict['system_prompt_identify'], 
        user_prompt_file_path=args_dict['user_prompt_identify'], 
        prompt_column_name=prompt_col_0, 
        tokenizer=tokenizer, 
        step=0, 
        aspects_with_definitions=None, 
        previous_step_output_column=None,
        previous_step_source_column=None,
        data_type = DATA_TYPE
    )

    df = generate_llm_output(df, args_dict['sampling_params_step0'], llm, tokenizer, prompt_column_name=prompt_col_0, output_column_name=output_col_0, data_type=DATA_TYPE )
    df.to_csv(os.path.join(temp_dir, "sr_step0_output.csv"), index=False)

    # Step 1: Parse Identify JSON
    prompt_col_1 = "json_prompt_step1"
    output_col_1 = "identify_json_output"
    df = generate_prompts(
        df.copy(), 
        system_prompt_file_path=args_dict['system_prompt_parse_json'], 
        user_prompt_file_path=args_dict['user_prompt_parse_json'], 
        prompt_column_name=prompt_col_1, 
        tokenizer=tokenizer, 
        step=1, 
        aspects_with_definitions=None, 
        previous_step_output_column=output_col_0,
        previous_step_source_column=None,
        data_type = DATA_TYPE
    )
    df = generate_llm_output(df, args_dict['sampling_params_step1'], llm, tokenizer, prompt_column_name=prompt_col_1, output_column_name=output_col_1,  data_type=DATA_TYPE)


    # Step 1.1: Parse Identify JSON for source
    prompt_col_1_1 = "json_prompt_step1_source"
    output_col_1_1 = "identify_json_source"
    df = generate_prompts(
        df.copy(), 
        system_prompt_file_path=args_dict['system_prompt_parse_json_source'], 
        user_prompt_file_path=args_dict['user_prompt_parse_json_source'], 
        prompt_column_name=prompt_col_1_1, 
        tokenizer=tokenizer, 
        step=1, 
        aspects_with_definitions=None, 
        previous_step_output_column=output_col_0,
        previous_step_source_column=None,
        data_type = DATA_TYPE
    )
    df = generate_llm_output(df, args_dict['sampling_params_step1'], llm, tokenizer, prompt_column_name=prompt_col_1_1, output_column_name=output_col_1_1, data_type=DATA_TYPE)
    df.to_csv(os.path.join(temp_dir, "sr_step1_output.csv"), index=False)
    
    # Step 2: Generate GS (Aspect: Value text)
    prompt_col_2 = "generate_prompt"
    output_col_2 = "generated_gs" # Raw text "Aspect: Value"
    df = generate_prompts(
        df.copy(), 
        system_prompt_file_path=args_dict['system_prompt_generate_gs'], 
        user_prompt_file_path=args_dict['user_prompt_generate_gs'], 
        prompt_column_name=prompt_col_2, 
        tokenizer=tokenizer, 
        step=2, 
        aspects_with_definitions=aspect_definitions_full, 
        previous_step_output_column=output_col_1,
        previous_step_source_column=output_col_1_1,
        data_type = DATA_TYPE
    )
    df = generate_llm_output(df, 
                        args_dict['sampling_params_step2'], 
                        llm, 
                        tokenizer, 
                        prompt_column_name=prompt_col_2, 
                        output_column_name=output_col_2,
                         data_type=DATA_TYPE)
    # df.to_csv(os.path.join(temp_dir, "sr_step2_output.csv"), index=False)

    # Step 3: Parse Final GS JSON
    prompt_col_3 = "generate_gs_json_prompt"
    output_col_3 = "generated_gs_json_output" # Final JSON
    df = generate_prompts(
        df.copy(), 
        system_prompt_file_path=args_dict['system_prompt_parse_gs_json'], 
        user_prompt_file_path=args_dict['user_prompt_parse_gs_json'], 
        prompt_column_name=prompt_col_3, 
        tokenizer=tokenizer, 
        step=3, 
        aspects_with_definitions=None, 
        previous_step_output_column=output_col_2,
        previous_step_source_column=None,
        data_type = DATA_TYPE
    )
    df = generate_llm_output(df, args_dict['json_sampling_params'], llm, tokenizer, prompt_column_name=prompt_col_3, output_column_name=output_col_3, verify_json=True, data_type=DATA_TYPE)
    df.to_csv(os.path.join(temp_dir, "sr_step3_output.csv"), index=False)

    
    prompt_col_3_1 = "generate_gs_json_prompt_source"
    output_col_3_1 = "generated_gs_json_output_source" # Final JSON
    df = generate_prompts(
        df.copy(), 
        system_prompt_file_path=args_dict['system_prompt_parse_gs_json_source'], 
        user_prompt_file_path=args_dict['user_prompt_parse_gs_json_source'], 
        prompt_column_name=prompt_col_3_1, 
        tokenizer=tokenizer, 
        step=3, 
        aspects_with_definitions=None, 
        previous_step_output_column=output_col_2,
        previous_step_source_column=None,
        data_type = DATA_TYPE
    )
    df = generate_llm_output(df, args_dict['json_sampling_params'], llm, tokenizer, prompt_column_name=prompt_col_3_1, output_column_name=output_col_3_1, verify_json=True, data_type=DATA_TYPE )
    
    # Step 3.2: Restructure the Source JSON into the final desired format
    logger.info("Restructuring the source JSON into the final nested format...")
    final_structured_col = "final_structured_source_json" # Name for the new column
    # Apply the new function from utils.py to each row of the messy JSON column
    df[final_structured_col] = df[output_col_3_1].apply(parse_and_restructure_source_json)
    logger.info("Final JSON restructuring complete.")

    df.to_csv(os.path.join(temp_dir, "sr_step3_initial_output.csv"), index=False)
    logger.info("Initial generation complete.")
    # --- END Placeholder ---

    if 'generated_gs_json_output' not in df.columns:
        logger.error("Missing 'generated_gs_json_output' column for initial generation. Please run VeritasLLM main.py first or integrate its logic.")
        if 'some_initial_output_col' in df.columns: 
             df = df.rename(columns={'some_initial_output_col': 'initial_generated_gs_json_output'})
        else: # Create dummy if not present for testing self-refine part
             logger.warning("Creating DUMMY 'initial_generated_gs_json_output' column for testing self-refine logic.")
             df['initial_generated_gs_json_output'] = df.apply(lambda x: json.dumps({"Brand": "InitialBrand", "Material": "InitialMaterial"}), axis=1)
    else:
        # df = df.rename(columns={'generated_gs_json_output': 'initial_generated_gs_json_output'})
        df['initial_generated_gs_json_output'] = df['generated_gs_json_output']

    logger.info("Initial generation step completed (or column renamed).")
    return df


def self_refine_main(args):
    # --- Setup ---
    # Sanitize model name for use in paths/filenames
    print_available_gpu_memory()
    # MODEL_NAME = re.sub(r'[^a-zA-Z0-9_]', '_', args.model_name)
    timestamp = args.timestamp
    MODEL_NAME = args.model_name
    NAMESPACE = args.namespace
    DATA_TYPE = args.data_type
    CATEG_NAME = args.category_name
    temp_dir = create_self_refine_temp_dir(args.base_path, timestamp, CATEG_NAME, MODEL_NAME, DATA_TYPE)
    INCLUDE_UMS_DEF = args.include_ums_def
    INCLUDE_UMS_EXPS = args.include_ums_exps
    INCLUDE_SELLER_TAGS = args.include_seller_tags
    INCLUDE_DES = args.include_des
    INCLUDE_IMAGES = args.include_images
    
    logger.info(f"Temporary files for this run will be in: {temp_dir}")

    # Load base data and aspect definitions (from UMS)
    logger.info("Loading base data and aspect definitions...")
    data_df_raw, aspects_df = get_data_fashion(args.raw_data_file_path, args.aspects_file_path)
    
    # Key `aspect_definitions_full` by CATEG_ID for easier lookup per item
    # Your transform_to_nested_aspect_rules_dict is keyed by LEAF_CATEG_NAME.
    # We need to adjust this or how it's used.
    # For now, let's assume it's keyed by CATEG_ID and only contains definitions.
    aspect_definitions_full = transform_to_nested_aspect_rules_dict(
        aspects_df, 
        category_name_col='CATEG_ID', # IMPORTANT: Ensure your function can key by int CATEG_ID
        tag_def_examples_col='TAG_DEF_EXAMPLES',
        include_ums_def=INCLUDE_UMS_DEF,
        include_ums_exps=INCLUDE_UMS_EXPS
    )

    aspect_definitions_full_ums_def = transform_to_nested_aspect_rules_dict(
        aspects_df, 
        category_name_col='CATEG_ID', # IMPORTANT: Ensure your function can key by int CATEG_ID
        tag_def_examples_col='TAG_DEF_EXAMPLES',
        include_ums_def=True,
        include_ums_exps=INCLUDE_UMS_EXPS
    )

    logger.info(f"Loaded {len(aspect_definitions_full)} category definitions.")

    # Filter for debug mode
    if args.debug_mode and not data_df_raw.empty:
        sample_size = args.debug_sample_size
        chunk_index = getattr(args, "debug_chunk_index", 0)
        total_rows = len(data_df_raw)

        start_idx = chunk_index * sample_size
        end_idx = start_idx + sample_size

        if start_idx >= total_rows:
            # fallback to last full or partial chunk
            start_idx = max(0, total_rows - sample_size)
            end_idx = total_rows
            logger.warning(f"Chunk index too large. Fallback to last {sample_size} rows.")
        data_df = data_df_raw.iloc[start_idx:end_idx].copy()
         
        logger.info(f"Debug mode: processing {len(data_df)} samples.")
    else:
        data_df = data_df_raw.copy()

    if data_df.empty:
        logger.error("No data to process after filtering. Exiting.")
        return

    # Load LLM and Tokenizer (using your existing get_llm)
    logger.info(f"Loading LLM: {args.model_cache_path} ({args.model_name})")
    llm, tokenizer = get_llm(
        args.model_cache_path,
        args.tensor_parallel_size,
        args.max_model_len,
        args.enable_prefix_caching,
        args.trust_remote_code,
        args.disable_log_stats,
        namespace=args.namespace # Pass namespace if get_llm needs it
    )

    # --- Initial Generation (using your VeritasLLM flow) ---
    if INCLUDE_UMS_EXPS and not INCLUDE_DES:
        sys_prompt_generate_gs_path = os.path.join(args.base_path, "system_prompts", "generate_gs_sup.txt")
        user_prompt_generate_gs_path = os.path.join(args.base_path, "user_prompts", "generate_gs_sup.txt")
    if INCLUDE_UMS_EXPS and INCLUDE_DES:
        sys_prompt_generate_gs_path = os.path.join(args.base_path, "system_prompts", "generate_gs_sup_des.txt")
        user_prompt_generate_gs_path = os.path.join(args.base_path, "user_prompts", "generate_gs_sup_des.txt")
    else:
        sys_prompt_generate_gs_path = os.path.join(args.base_path, "system_prompts", "generate_gs.txt")
        user_prompt_generate_gs_path = os.path.join(args.base_path, "user_prompts", "generate_gs.txt")

    sampling_kwargs = {
        'max_tokens': args.max_tokens,
        'temperature': args.temperature
    }

    # Conditionally add the extra parameters if we are in multimodal mode
    if INCLUDE_IMAGES:
        print("Multimodal mode: Adding restrictive sampling parameters (top_p, top_k, etc.).")
        sampling_kwargs['top_p'] = args.top_p
        sampling_kwargs['top_k'] = args.top_k
        sampling_kwargs['repetition_penalty'] = args.repetition_penalty
    else:
        print("Text-only mode: Using standard sampling parameters.")

    base_sampling_params = SamplingParams(**sampling_kwargs)

    if INCLUDE_IMAGES:
        print("✅ Multimodal model: Using standard sampling for JSON (no guided decoding).")
        # For VLMs, guided decoding is not supported. Use the same params as other steps.
        json_sampling_params = base_sampling_params
    else:
        json_sampling_params = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature, guided_decoding=GuidedDecodingParams(json={"type": "object", "additionalProperties": {"type": "string"}}, backend="outlines"))
    
    args_main_py_style = {
        'system_prompt_identify': os.path.join(args.base_path, "system_prompts", "identify_item.txt"),
        'user_prompt_identify': os.path.join(args.base_path, "user_prompts", "identify_item.txt"),
        'system_prompt_parse_json': os.path.join(args.base_path, "system_prompts", "parse_json.txt"),
        'user_prompt_parse_json': os.path.join(args.base_path, "user_prompts", "parse_json.txt"),
        'system_prompt_parse_json_source': os.path.join(args.base_path, "system_prompts", "parse_json_source.txt"),
        'user_prompt_parse_json_source': os.path.join(args.base_path, "user_prompts", "parse_json_source.txt"),
        'system_prompt_generate_gs': sys_prompt_generate_gs_path,
        'user_prompt_generate_gs': user_prompt_generate_gs_path,
        'system_prompt_parse_gs_json': os.path.join(args.base_path, "system_prompts", "generate_gs_parse_json.txt"),
        'user_prompt_parse_gs_json': os.path.join(args.base_path, "user_prompts", "generate_gs_parse_json.txt"),
        'system_prompt_parse_gs_json_source': os.path.join(args.base_path, "system_prompts", "generate_gs_parse_json_source.txt"),
        'user_prompt_parse_gs_json_source': os.path.join(args.base_path, "user_prompts", "generate_gs_parse_json_source.txt"),
        'sampling_params_step0': base_sampling_params,
        'sampling_params_step1': base_sampling_params,
        'sampling_params_step2': base_sampling_params,
        'json_sampling_params': json_sampling_params,
    }
    # This call is a placeholder. Replace with your actual integrated VeritasLLM pipeline.
    # For this to work, run_initial_generation_step needs to be the actual 4-step process from your main.py
    data_df = run_initial_generation_step(data_df, args_main_py_style, llm, tokenizer, aspect_definitions_full_ums_def, temp_dir, DATA_TYPE)
    print("initial data_df we obtained", data_df.info())
    # Let's assume for now 'data_df' already contains 'generated_gs_json_output'
    # If not, you need to run your original main.py first and load its output,
    # OR refactor main.py's logic into functions callable here.
    # For a quick test, we rename it if it exists from a previous run.

    logger.info("Extracting reasoning steps from initial raw output...")
    # Ensure the 'identify_raw_output' column exists
    if 'identify_raw_output' in data_df.columns:
        # Apply the extraction function to each row and store the result in a new column
        data_df['reasoning_steps_text'] = data_df['identify_raw_output'].apply(extract_reasoning_steps)
        
        # Print a sample for inspection
        if not data_df.empty:
            logger.info("Sample of extracted reasoning steps:")
            print("---")
            print(data_df['reasoning_steps_text'].iloc[0])
            print("---")
    else:
        logger.warning("'identify_raw_output' column not found. Cannot extract reasoning steps.")
        data_df['reasoning_steps_text'] = ""  # Create an empty column to prevent downstream errors
    # =========================================================================

    # Merge scores back into the main dataframe
    df_scores = pre_calculate_scores_from_source_json(data_df, 'generated_gs_json_output_source')
    data_df = data_df.merge(df_scores, on="ITEM_ID")
    
    if 'generated_gs_json_output' in data_df.columns:
         data_df = data_df.rename(columns={'generated_gs_json_output': 'current_gs_json_output'})
         logger.info("Found 'generated_gs_json_output', renamed to 'current_gs_json_output' for self-refine loop.")
    else:
         logger.error("Initial 'generated_gs_json_output' column not found. Please ensure it's generated by VeritasLLM main.py first.")
         # As a fallback for testing the loop structure, create a dummy one:
         logger.warning("Creating DUMMY 'current_gs_json_output' for self-refine testing.")
         data_df['current_gs_json_output'] = df.apply(lambda x: json.dumps({"Brand": "DummyBrand", "Material": "DummyMaterial"}), axis=1)


    # --- Self-Refine Loop ---
    # System/User prompt paths for feedback and refinement steps
    sys_feedback_prompt_path = os.path.join(args.base_path, "system_prompts", "system_feedback_analysis.txt") # New prompt
    user_feedback_prompt_path = os.path.join(args.base_path, "user_prompts", "user_feedback_analysis.txt")   # New prompt
    sys_synthesis_prompt_path = os.path.join(args.base_path, "system_prompts", "system_feedback_synthesis.txt") # New prompt
    user_synthesis_prompt_path = os.path.join(args.base_path, "user_prompts", "user_feedback_synthesis.txt")   # New prompt
    sys_refine_prompt_path = os.path.join(args.base_path, "system_prompts", "system_refine.txt")     # New prompt
    user_refine_prompt_path = os.path.join(args.base_path, "user_prompts", "user_refine.txt")       # New prompt

    # Sampling parameters for feedback and refinement (can be different)
    if INCLUDE_IMAGES:
        feedback_sampling_params = base_sampling_params
        synthesis_sampling_params = base_sampling_params
        refine_sampling_params = json_sampling_params
    else:
        feedback_sampling_params = SamplingParams(max_tokens=args.feedback_max_tokens, temperature=args.feedback_temperature)
        synthesis_sampling_params = SamplingParams(max_tokens=args.synthesis_max_tokens, temperature=args.synthesis_temperature)
        refine_sampling_params = SamplingParams(max_tokens=args.refine_max_tokens, temperature=args.refine_temperature, guided_decoding=GuidedDecodingParams(json={"type": "object", "additionalProperties": {"type": "string"}}, backend="outlines"))

    all_iterations_data = [] # To store data from each iteration for analysis

    for attempt in range(args.max_refine_attempts):
        logger.info(f"\n--- Self-Refine Attempt: {attempt + 1}/{args.max_refine_attempts} ---")
        
        analysis_prompts = []
        for idx, row in data_df.iterrows():

            prompt = generate_self_refine_prompt(
                data_row=row,
                tokenizer=tokenizer,
                system_prompt_path=sys_feedback_prompt_path,
                user_prompt_path=user_feedback_prompt_path,
                step_type="feedback",
                aspect_definitions_all=aspect_definitions_full, # Pass the full dict
                data_type = DATA_TYPE, 
                current_json_output=row['current_gs_json_output']
            )
            analysis_prompts.append(prompt)
        data_df[f'analysis_prompt_attempt_{attempt+1}'] = analysis_prompts
        # Generate Feedback
        logger.info("Generating feedback analysis...")
        # Note: generate_llm_output adds a column to data_df
        data_df = generate_llm_output(
            data_df,
            feedback_sampling_params,
            llm,
            tokenizer,
            prompt_column_name=f'analysis_prompt_attempt_{attempt+1}',
            output_column_name=f'analysis_output_attempt_{attempt+1}',
            data_type=DATA_TYPE 
        )
        logger.info("Feedback analysis complete.")
        
        logger.info("Step 2b: Synthesizing actionable advice from analysis...")
        synthesis_prompts = []
        for idx, row in data_df.iterrows():
            
            prompt = generate_self_refine_prompt(
                data_row=row, tokenizer=tokenizer,
                system_prompt_path=sys_synthesis_prompt_path, # Use new synthesis prompts
                user_prompt_path=user_synthesis_prompt_path,
                step_type="synthesis", # New step type
                aspect_definitions_all=aspect_definitions_full, # Pass it, though prompt might not use all
                data_type=DATA_TYPE,
                current_json_output=row['current_gs_json_output'],
                feedback_text=row[f'analysis_output_attempt_{attempt+1}'] # Use analysis as input
            )
            synthesis_prompts.append(prompt)
        data_df[f'synthesis_prompt_attempt_{attempt+1}'] = synthesis_prompts

        data_df = generate_llm_output(
            data_df, synthesis_sampling_params, llm, tokenizer,
            prompt_column_name=f'synthesis_prompt_attempt_{attempt+1}',
            output_column_name=f'feedback_output_attempt_{attempt+1}',
            data_type=DATA_TYPE 
        )
        logger.info("Actionable advice synthesis complete.")
        # data_df[[f'analysis_prompt_attempt_{attempt+1}',f'analysis_output_attempt_{attempt+1}']].to_csv(os.path.join(temp_dir, f"sr_analysis_attempt_{attempt+1}.csv"), index=False)
        # data_df[[f'synthesis_prompt_attempt_{attempt+1}',f'feedback_output_attempt_{attempt+1}']].to_csv(os.path.join(temp_dir, f"sr_synthesis_attempt_{attempt+1}.csv"), index=False)

        data_df[[f'analysis_prompt_attempt_{attempt+1}',f'analysis_output_attempt_{attempt+1}',f'synthesis_prompt_attempt_{attempt+1}',f'feedback_output_attempt_{attempt+1}']].to_csv(os.path.join(temp_dir, f"sr_feedback_attempt_{attempt+1}.csv"), index=False)
        if data_df[f'feedback_output_attempt_{attempt+1}'].str.contains("The current JSON output is correct.", case=False, na=False).all():
            logger.info("All outputs marked as correct by feedback. Stopping refinement.")
            break

        # Generate Refinement Prompt
        refine_prompts = []
        for idx, row in data_df.iterrows():
            prompt = generate_self_refine_prompt(
                data_row=row,
                tokenizer=tokenizer,
                system_prompt_path=sys_refine_prompt_path,
                user_prompt_path=user_refine_prompt_path,
                step_type="refine",
                aspect_definitions_all=aspect_definitions_full, # Pass the full dict
                data_type = DATA_TYPE,
                current_json_output=row['current_gs_json_output'], # This is the one to be refined
                feedback_text=row[f'feedback_output_attempt_{attempt+1}']
            )
            refine_prompts.append(prompt)
        data_df[f'refine_prompt_attempt_{attempt+1}'] = refine_prompts

        # Generate Refined Output
        logger.info("Generating refined output...")
        data_df = generate_llm_output(
            data_df,
            refine_sampling_params, # Use refine_sampling_params, ensure JSON output
            llm,
            tokenizer,
            prompt_column_name=f'refine_prompt_attempt_{attempt+1}',
            output_column_name=f'refined_gs_json_output_attempt_{attempt+1}',
            verify_json=True, # Important for refinement step
            data_type=DATA_TYPE 
        )
        logger.info("Refinement generation complete.")
        data_df[[f'refine_prompt_attempt_{attempt+1}',f'refined_gs_json_output_attempt_{attempt+1}']].to_csv(os.path.join(temp_dir, f"sr_refine_attempt_{attempt+1}.csv"), index=False)

        # Update current_gs_json_output for the next iteration
        data_df['current_gs_json_output'] = data_df[f'refined_gs_json_output_attempt_{attempt+1}']
        
        # Store data for this iteration (optional, for detailed analysis)
        # iter_data = data_df[['ITEM_ID', 'current_gs_json_output', f'feedback_output_attempt_{attempt+1}', f'refined_gs_json_output_attempt_{attempt+1}']].copy()
        # iter_data['attempt'] = attempt + 1
        # all_iterations_data.append(iter_data)

    # --- Save Final Results ---
    # The final refined output is in the last 'refined_gs_json_output_attempt_X' column
    # or in 'current_gs_json_output' after the loop.
    final_output_col = f'refined_gs_json_output_attempt_{args.max_refine_attempts}'
    if final_output_col not in data_df.columns and args.max_refine_attempts > 0 : # Handle if loop didn't run max times
        final_output_col = f'refined_gs_json_output_attempt_{attempt+1}' # Use last actual attempt
    

    common_columns = ['ITEM_ID', 'title', "seller_aspects", "category_name", "CATEG_ID"]

    if final_output_col in data_df.columns:
        data_df = data_df.rename(columns={final_output_col: 'final_self_refined_gs_json_output'})
        output_columns_to_save = common_columns + ['initial_generated_gs_json_output', 'final_self_refined_gs_json_output'] # Add more as needed
        # Add all feedback and intermediate refinement columns if you want detailed logs
        for i in range(args.max_refine_attempts): # or range(attempt + 1)
             if f'analysis_output_attempt_{i+1}' in data_df.columns:
                 output_columns_to_save.append(f'analysis_output_attempt_{i+1}')
             
             if f'feedback_output_attempt_{i+1}' in data_df.columns:
                 output_columns_to_save.append(f'feedback_output_attempt_{i+1}')
             if f'refined_gs_json_output_attempt_{i+1}' in data_df.columns and f'refined_gs_json_output_attempt_{i+1}' != 'final_self_refined_gs_json_output':
                 output_columns_to_save.append(f'refined_gs_json_output_attempt_{i+1}')

    else: # If no refinement attempts were made or loop was skipped.
        if 'initial_generated_gs_json_output' in data_df.columns:
            data_df = data_df.rename(columns={'initial_generated_gs_json_output': 'final_self_refined_gs_json_output'})
        output_columns_to_save = common_columns + ['final_self_refined_gs_json_output']

    final_col_name = 'final_self_refined_gs_json_output'
    final_col_name_formatted = 'final_self_refined_gs_json_output_formatted'
    # Check if the final column exists before trying to transform it
    if final_col_name in data_df.columns:
        logger.info(f"Converting final output column '{final_col_name}' to list format...")
        # Apply the conversion function to the entire column
        # This will overwrite the simple JSON with the desired list-based JSON
        data_df[final_col_name_formatted] = data_df[final_col_name].apply(convert_simple_json_to_list_format)
        logger.info("Conversion to list format complete.")
    else:
        logger.warning(f"Final output column '{final_col_name}' not found. Skipping list format conversion.")
    output_columns_to_save = output_columns_to_save + ['final_self_refined_gs_json_output_formatted']

    # Ensure only existing columns are selected
    output_columns_to_save = [col for col in output_columns_to_save if col in data_df.columns]

    logger.info(f"Saving final self-refined outputs to: {args.output_file_path}")
    save_dataframe_to_pickle(data_df[output_columns_to_save], args.output_file_path)
    
    # Save a CSV for easier inspection as well
    # csv_output_path = args.output_file_path.replace(".pickle", ".csv")
    csv_output_path = os.path.join(temp_dir, f"sr_final.csv")
    data_df[output_columns_to_save].to_csv(csv_output_path, index=False)
    logger.info(f"Also saved CSV to: {csv_output_path}")

    logger.info("Self-Refine process completed.")


def parse_self_refine_args():
    parser = argparse.ArgumentParser(description="VeritasLLM Self-Refine Script")
    
    # Inherit or re-define necessary args from your main.py's parse_args
    # Data parameters
    parser.add_argument("--base_path", type=str, default="/data/ebay-lvs-a100/notebooks/zzhang12/VeritasLLM", help="Base path of the project")
    parser.add_argument("--category_name", type=str, default="fashion", help="Category name") # You might not need this if aspects_df is global
    parser.add_argument("--raw_data_file_path", type=str, required=True, help="Path to the raw data CSV file (SAMP_ITEM_FASHION_CATG_TAG_DESC_SPEC_1_decoded.csv)")
    parser.add_argument("--aspects_file_path", type=str, required=True, help="Path to the aspects definition CSV file (FASHION_CATG_FINAL.csv)")
    parser.add_argument("--output_file_path", type=str, required=True, help="Path to save the final self-refined output pickle file")
    parser.add_argument(
        "--include_ums_def",
        action="store_true",
        help="Include UMS def rows in the generation process (default: False)"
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

    parser.add_argument(
        "--include_images",
        action="store_true",
        help="Include product images as part of the input context."
    )

    # Model parameters (reuse from your main.py's parser)
    parser.add_argument("--model_cache_path", type=str, required=True, help="Path to the LLM cache")
    parser.add_argument("--model_name", type=str, default="Qwen2.5-72B-Instruct", help="Name of the model being used")
    parser.add_argument("--tensor_parallel_size", type=int, default=2, help="Tensor parallel size for vLLM")
    parser.add_argument("--max_model_len", type=int, default=7 * 1024, help="Maximum model length for vLLM") # Adjusted from 7*1048
    parser.add_argument("--enable_prefix_caching", type=bool, default=True) # vLLM param
    parser.add_argument("--trust_remote_code", type=bool, default=True, help="Trust remote code")
    parser.add_argument("--disable_log_stats", type=bool, default=True) # vLLM param
    parser.add_argument("--namespace", type=str, default="ebay-lvs-a100", help="Namespace (used in get_llm if needed)")
    parser.add_argument(
        "--system_prompt_file_path",
        type=str,
        required=True,
        help="Path to the system prompt file",)
    parser.add_argument(
        "--user_prompt_file_path",
        type=str,
        required=True,
        help="Path to the user prompt file",)

    # Sampling parameters (might need separate for feedback vs refine)
    parser.add_argument("--max_tokens", type=int, default=4096, help="Default max new tokens for generation steps") # General max_tokens
    parser.add_argument("--max_long_tokens", type=int, default=16 * 1024, help="Maximum model length for long contexts") # OLD: 7 * 1024
    parser.add_argument("--temperature", type=float, default=0.0, help="Default temperature for generation steps") # General temperature
    parser.add_argument("--top_p", type=float, default=1.0, help="Nucleus sampling probability.")
    parser.add_argument("--top_k", type=int, default=-1, help="Top-k sampling. -1 disables it.")
    parser.add_argument("--repetition_penalty", type=float, default=1.0, help="Penalty for repeating tokens.")

    parser.add_argument("--feedback_max_tokens", type=int, default=16 * 1024, help="Max new tokens for feedback analysis generation")
    parser.add_argument("--feedback_temperature", type=float, default=0.0, help="Temperature for feedback analysis generation (can be higher for more diverse feedback)")
    parser.add_argument("--synthesis_max_tokens", type=int, default=8 * 1024, help="Max new tokens for feedback synthesis generation")
    parser.add_argument("--synthesis_temperature", type=float, default=0.0, help="Temperature for feedback synthesis generation (can be higher for more diverse feedback)")
    parser.add_argument("--refine_max_tokens", type=int, default=4096, help="Max new tokens for refinement generation")
    parser.add_argument("--refine_temperature", type=float, default=0.0, help="Temperature for refinement generation (usually low for precision)")


    # Self-Refine specific parameters
    parser.add_argument("--max_refine_attempts", type=int, default=3, help="Maximum number of self-refinement iterations")
    
    parser.add_argument("--debug_mode", action="store_true", help="Enable debug mode (process a small subset)")
    parser.add_argument("--debug_sample_size", type=int, default=5, help="Number of samples to process in debug mode")
    parser.add_argument("--debug_chunk_index", type=int, default=0, help="Which chunk to use (0-based).")
    parser.add_argument(
        "--timestamp", type=str, required=False, help="Timestamp string passed from the shell script"
    )
    parser.add_argument(
        "--data_type", type=str, required=False, help="Data used to run, including: seller_tags, titles, descriptions, ums_values, multi_val"
    )
    parser.add_argument("--no-debug_mode", dest="debug_mode", action="store_false") # Alternative way to set False
    # parser.set_defaults(debug_mode=False)


    return parser.parse_args()


if __name__ == "__main__":
    logger.info("Starting Self-Refine Process...")
    sr_args = parse_self_refine_args()
    self_refine_main(sr_args)