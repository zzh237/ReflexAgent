import os 
import pandas as pd
import logging
import json
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

def parse_json_output(json_str, core_aspects):
    """
    Parses the JSON string and extracts values for core aspects.
    Returns a dictionary with core aspects as keys.
    Treats empty string values from JSON as None for scoring.
    """
    try:
        # Ensure json_str is a string before trying to load
        if not isinstance(json_str, str):
            # Handle NaN or other non-string types gracefully
            if pd.isna(json_str):
                return {aspect: None for aspect in core_aspects}
            json_str = str(json_str) # Attempt to convert to string

        data = json.loads(json_str)
        if not isinstance(data, dict):
            return {aspect: None for aspect in core_aspects}
    except (json.JSONDecodeError, TypeError): # Catch errors if json_str is not valid JSON
        return {aspect: None for aspect in core_aspects} # Return all None on error
    
    return {aspect: data.get(aspect) if data.get(aspect) != "" else None for aspect in core_aspects}

def score_aspect_agreement(outputs_for_aspect: list):
    """
    Scores agreement for a single aspect across multiple model outputs (assuming 3 models).
    Returns: list of scores (0 or 1) for each model.
    """
    if len(outputs_for_aspect) != 3:
        # logger.warning(f"score_aspect_agreement expected 3 outputs, got {len(outputs_for_aspect)}. Returning all zeros.")
        return [0] * len(outputs_for_aspect) # Or handle differently

    m1_out, m2_out, m3_out = outputs_for_aspect
    scores = [0, 0, 0]

    # Case 1: All three are identical (and not None)
    if m1_out is not None and m1_out == m2_out == m3_out:
        scores = [1, 1, 1]
    # Case 2: Two are identical (and not None), the third is different or None
    elif m1_out is not None and m1_out == m2_out:
        scores[0] = 1
        scores[1] = 1
    elif m1_out is not None and m1_out == m3_out:
        scores[0] = 1
        scores[2] = 1
    elif m2_out is not None and m2_out == m3_out:
        scores[1] = 1
        scores[2] = 1
    # Case 3: All three are different (or some are None in a way not covered above)
    # For now, if none of the above, scores remain [0,0,0] for exact match logic.
    # This is where you'd implement your string similarity logic if desired.

    return scores



def compute_agreement_scores(df_merged,
                             core_aspects=None,
                             model_columns=None,
                             display_results=True):
    if core_aspects is None:
        core_aspects = ["Brand", "Model", "Product Line", "Department", "Material"]

    if model_columns is None or len(model_columns) < 2:
        raise ValueError("Please provide at least 2 model columns.")

    # Step 1: Parse model outputs
    for model_col in model_columns:
        if model_col in df_merged.columns:
            df_merged[f"parsed_{model_col}"] = df_merged[model_col].apply(lambda x: parse_json_output(x, core_aspects))
        else:
            logger.warning(f"{model_col} not found in df_merged.")

    # Step 2: Score per aspect
    for aspect in core_aspects:
        if len(model_columns) == 2:
            # Score for pairwise match
            score_col = f"score_match_{aspect}"
            df_merged[score_col] = 0
            for idx, row in df_merged.iterrows():
                val1 = row.get(f"parsed_{model_columns[0]}", {}).get(aspect)
                val2 = row.get(f"parsed_{model_columns[1]}", {}).get(aspect)
                # if val1 is not None and val1 == val2:
                val1_clean = val1.strip() if isinstance(val1, str) else ""
                val2_clean = val2.strip() if isinstance(val2, str) else ""
                if val1_clean == val2_clean:
                    df_merged.at[idx, score_col] = 1
        else:
            # Score for multi-model agreement
            for model_col in model_columns:
                df_merged[f"score_{model_col}_{aspect}"] = 0

            for idx, row in df_merged.iterrows():
                outputs = [row.get(f"parsed_{col}", {}).get(aspect) for col in model_columns]
                scores = score_aspect_agreement(outputs)
                for i, model_col in enumerate(model_columns):
                    df_merged.at[idx, f"score_{model_col}_{aspect}"] = scores[i]

    # Step 3: Aggregate total score
    if len(model_columns) == 2:
        score_cols = [f"score_match_{aspect}" for aspect in core_aspects]
        df_merged["total_score_match"] = df_merged[score_cols].sum(axis=1)
    else:
        for model_col in model_columns:
            score_cols = [f"score_{model_col}_{aspect}" for aspect in core_aspects]
            df_merged[f"total_score_{model_col}"] = df_merged[score_cols].sum(axis=1)

    # Step 4: Display
    if display_results:
        display_cols = ['ITEM_ID', 'title'] + [f"parsed_{col}" for col in model_columns]
        if len(model_columns) == 2:
            display_cols += [f"score_match_{aspect}" for aspect in core_aspects] + ["total_score_match"]
        else:
            for aspect in core_aspects:
                display_cols += [f"score_{m}_{aspect}" for m in model_columns]
            display_cols += [f"total_score_{m}" for m in model_columns]
        display_cols = [c for c in display_cols if c in df_merged.columns]

        print(df_merged[display_cols].head(2).to_string())
        if len(model_columns) == 2:
            print(f"\nTotal agreement score across all rows: {df_merged['total_score_match'].sum()}")
        else:
            total_scores = df_merged[[f"total_score_{m}" for m in model_columns]].sum()
            print(total_scores.sort_values(ascending=False).to_string())

    return df_merged


def compute_average_aspect_scores(df, core_aspects=None, model_columns=None):
    """
    Compute the average score for each aspect per model (i.e., mean agreement rate),
    but avoid printing duplicate values if multiple model_columns map to the same score column.
    """
    total_records = len(df)
    if total_records == 0:
        print("DataFrame is empty.")
        return

    if core_aspects is None:
        core_aspects = ["Brand", "Model", "Product Line", "Department", "Material"]
    if model_columns is None or len(model_columns) < 2:
        raise ValueError("Please provide at least 2 model columns.")

    print("\n=== Average Agreement Score Per Aspect ===")
    printed = set()
    for aspect in core_aspects:
        for model_col in model_columns:
            col_name = f"score_{model_col}_{aspect}" if f"score_{model_col}_{aspect}" in df.columns else f"score_match_{aspect}"
            key = (aspect, col_name)
            if col_name in df.columns and key not in printed:
                total_ones = df[col_name].sum()
                avg_score = total_ones / total_records
                print(f"{model_col} - {aspect}: {total_ones} / {total_records} =  {avg_score:.3f}")
                printed.add(key)





    

def generate_dpo_preference_data(
    df_merged,
    target_model_col,
    compare_model_cols,
    prompt_csv_dir,
    prompt_csv_name="step3_output.csv",
    prompt_column="generated_gs_json_prompt",
    save_to_csv=True,
    output_name="dpo_preference_data_for_finetuning.csv"
    ):
    """
    Generate DPO preference data by comparing a target model against others.

    Parameters:
    - df_merged: merged dataframe containing model outputs and scores
    - target_model_col: the column name for the target model
    - compare_model_cols: list of model column names to compare against
    - prompt_csv_dir: directory containing the step3_output.csv file for prompt lookup
    - prompt_csv_name: name of the prompt CSV (default: step3_output.csv)
    - prompt_column: the column containing prompt strings in the CSV
    - save_to_csv: whether to save result to CSV
    - output_name: name of the output CSV file

    Returns:
    - df_dpo_prefs: DataFrame with prompt, chosen, rejected
    """
    prompt_path = os.path.join(prompt_csv_dir, prompt_csv_name)
    logger.info(f"Loading prompt data from: {prompt_path}")
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt CSV not found at: {prompt_path}")

    prompt_df = pd.read_csv(prompt_path)
    prompt_df = (
        prompt_df[["ITEM_ID", prompt_column]]
        .rename(columns={prompt_column: "prompt_for_dpo"})
    )

    df_merged = df_merged.merge(
        prompt_df,
        on="ITEM_ID",
        how="left",
        validate="one_to_one"
    )

    if 'prompt_for_dpo' not in df_merged.columns:
        logger.warning("'prompt_for_dpo' not found. Using title as fallback.")
        df_merged['prompt_for_dpo'] = [
            f"Extract attributes for item: {title}" for title in df_merged['title']
        ]

    dpo_preference_data = []
    for _, row in df_merged.iterrows():
        t_score_col = f"total_score_{target_model_col}"
        if pd.isna(row.get(t_score_col)) or pd.isna(row.get(target_model_col)):
            continue

        target_score = row[t_score_col]
        target_output = str(row[target_model_col])
        best_output = None
        best_score = -1

        for comp_col in compare_model_cols:
            comp_score_col = f"total_score_{comp_col}"
            if pd.isna(row.get(comp_score_col)) or pd.isna(row.get(comp_col)):
                continue

            score = row[comp_score_col]
            if score > target_score and score > best_score:
                best_score = score
                best_output = str(row[comp_col])

        if best_output:
            dpo_preference_data.append({
                "prompt": row["prompt_for_dpo"],
                "chosen": best_output,
                "rejected": target_output
            })

    df_dpo_prefs = pd.DataFrame(dpo_preference_data)

    if save_to_csv:
        out_dir = os.path.join(prompt_csv_dir, "dpo")
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, output_name)
        df_dpo_prefs.to_csv(output_path, index=False)
        logger.info(f"DPO preference data saved to: {output_path}")

    return df_dpo_prefs

def load_and_merge_model_outputs(base_path=None, bases=None, aspect_definitions=None, verbose=True):
    """
    Loads and merges model outputs from multiple experiment directories.
    
    Parameters:
    - base_path: shared root directory (optional)
    - bases: list of (column_tag, subpath_or_fullpath)
    - aspect_definitions: dictionary mapping CATEG_ID to UMS definitions (optional)
    - verbose: whether to print progress and show merged DataFrame

    Returns:
    - df_merged: merged pandas DataFrame
    """

    key_cols = ["ITEM_ID", "title", "seller_aspects", "category_name", "CATEG_ID"]

    # Default base path
    if base_path is None:
        base_path = "/data/ebay-lvs-h200/notebooks/zzhang12/VeritasLLM/veritasllm/temp"

    # Default list of (tag, subdir)
    if bases is None:
        bases = [
            ("Llama3.3-70B_with_seller_tags_ums_exps",   "seller_tags_ums_exps/20250623_233950_Llama-3.3-70B-Instruct"),
            # ("DeepSeekR1_with_seller",     "20250613_164730_DeepSeek-R1-Distill-Llama-70B"),
            # ("Qwen2.5-72B_with_seller",    "seller_tags/20250613_165003_Qwen2.5-72B-Instruct"),
            ("Llama3.3-70B_with_seller_tags",     "seller_tags/20250623_234108_Llama-3.3-70B-Instruct"),
            # ("DeepSeekR1_no_seller",       "20250613_184917_DeepSeek-R1-Distill-Llama-70B"),
            # ("Qwen2.5-72B_no_seller",      "20250613_184334_Qwen2.5-72B-Instruct"),
        ]

    df_list = []

    for tag, path in bases:
        full_path = os.path.join(base_path, path) if not os.path.isabs(path) else path
        csv_path = os.path.join(full_path, "step3_output.csv")

        if verbose:
            print(f"Loading {tag} → {csv_path}")
        
        df = pd.read_csv(csv_path)

        # Drop unused columns
        if "description" in df.columns:
            df = df.drop(columns=["description"])
        
        # Keep only key columns + generated output
        df = df[key_cols + ["generated_gs_json_output"]]
        df = df.rename(columns={"generated_gs_json_output": tag})
        df_list.append(df)

    # Merge all DataFrames on key columns
    df_merged = df_list[0]
    for df_other in df_list[1:]:
        df_merged = df_merged.merge(
            df_other, on=key_cols, how="left", validate="one_to_one"
        )

    # Add ums_def column if aspect_definitions are provided
    if aspect_definitions is not None:
        df_merged['ums_def'] = df_merged['CATEG_ID'].map(aspect_definitions)

    if verbose:
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        print("=== Merged Comparison Preview ===")
        # display(df_merged.head(20))
        display(df_merged.drop(columns=['ums_def'], errors='ignore').head(20).copy())

    return df_merged


def merge_model_outputs_with_metadata(df_main, model_paths, model_names, cols_to_merge=None, verbose=True):
    """
    Merge metadata columns from multiple model folders into df_main based on ITEM_ID.
    
    Parameters:
    - df_main: pd.DataFrame, the main dataframe (e.g., df_merged)
    - model_paths: list of strings, paths to model output folders
    - model_names: list of strings, names of the models (must match order of model_paths)
    - cols_to_merge: list of strings, columns to extract and suffix per model (default: commonly used columns)
    - verbose: bool, whether to print info

    Returns:
    - merged_df: pd.DataFrame
    """
    if cols_to_merge is None:
        cols_to_merge = [
            "identify_prompt",
            "identify_raw_output",
            "json_prompt",
            "identify_json_output",
            "generate_prompt",
            "generated_gs",
            "generated_gs_json_prompt",
            "generated_gs_json_output"
        ]
    
    df_result = df_main.copy()

    for model_path, model_name in zip(model_paths, model_names):
        try:
            df_temp = pd.read_csv(os.path.join(model_path, "step3_output.csv"))
        except Exception as e:
            print(f"[ERROR] Failed to load from {model_path}: {e}")
            continue

        if "ITEM_ID" not in df_temp.columns:
            print(f"[WARNING] No ITEM_ID column in {model_path}, skipping.")
            continue

        # Subset and rename
        available_cols = [col for col in cols_to_merge if col in df_temp.columns]
        df_temp_subset = df_temp[["ITEM_ID"] + available_cols].copy()
        rename_dict = {col: f"{col}_{model_name}" for col in available_cols}
        df_temp_subset.rename(columns=rename_dict, inplace=True)

        # Merge
        df_result = df_result.merge(df_temp_subset, on="ITEM_ID", how="left", validate="one_to_one")

        if verbose:
            print(f"[INFO] Merged {len(df_temp_subset)} rows from {model_name} ({model_path})")

    return df_result




# def compute_agreement_scores(df_merged,
#                              core_aspects=None, 
#                              model_columns=None, 
#                              display_results=True):
#     if core_aspects is None:
#         core_aspects = ["Brand", "Model", "Product Line", "Department", "Material"]

#     if model_columns is None:
#         model_columns = [
#             "Llama3.3-70B_with_seller",
#             "DeepSeekR1_with_seller",
#             "Qwen2.5-72B_with_seller"
#         ]

#     # Step 1: Parse JSON outputs
#     logger.info("Parsing JSON outputs for model columns...")
#     for model_col in model_columns:
#         if model_col in df_merged.columns:
#             parsed_col = f"parsed_{model_col}"
#             df_merged[parsed_col] = df_merged[model_col].apply(lambda x: parse_json_output(x, core_aspects))
#         else:
#             logger.warning(f"{model_col} not found in df_merged.")

#     # Step 2: Initialize score columns
#     logger.info("Initializing per-aspect score columns...")
#     for aspect in core_aspects:
#         for model_col in model_columns:
#             df_merged[f"score_{model_col}_{aspect}"] = 0

#     # Step 3: Compute agreement scores row by row
#     logger.info("Computing agreement scores per row...")
#     for idx, row in df_merged.iterrows():
#         aspect_outputs = {aspect: [] for aspect in core_aspects}
#         for model_col in model_columns:
#             parsed_data = row.get(f"parsed_{model_col}", {})
#             for aspect in core_aspects:
#                 aspect_outputs[aspect].append(parsed_data.get(aspect))

#         for aspect in core_aspects:
#             outputs = aspect_outputs[aspect]
#             if len(outputs) == len(model_columns):
#                 scores = score_aspect_agreement(outputs)
#                 for i, model_col in enumerate(model_columns):
#                     df_merged.at[idx, f"score_{model_col}_{aspect}"] = scores[i]

#     # Step 4: Compute total scores
#     logger.info("Aggregating total scores per model...")
#     for model_col in model_columns:
#         score_cols = [f"score_{model_col}_{aspect}" for aspect in core_aspects]
#         df_merged[f"total_score_{model_col}"] = df_merged[score_cols].sum(axis=1)

#     # Step 5: Display
#     if display_results:
#         cols_to_display = ['ITEM_ID', 'title']
#         cols_to_display += [f"parsed_{m}" for m in model_columns if f"parsed_{m}" in df_merged.columns]
#         for aspect in core_aspects:
#             cols_to_display += [f"score_{m}_{aspect}" for m in model_columns]
#         cols_to_display += [f"total_score_{m}" for m in model_columns]
#         cols_to_display = [c for c in cols_to_display if c in df_merged.columns]

#         logger.info("--- Preview of Scored DataFrame ---")
#         print(df_merged[cols_to_display].head(20).to_string())

#     # step 6: Calculate the score for each column
#     total_score_columns_to_sum = [f"total_score_{model_col}" for model_col in model_columns]

#     # Calculate the score for every model
#     sum_of_total_scores_per_model = df_merged[total_score_columns_to_sum].sum(axis=0) # axis=0 get sum for each column

#     print(sum_of_total_scores_per_model.sort_values(ascending=False).to_string())

#     return df_merged
