# evaluation_script.py
import pandas as pd
import json
import ast  # For safely evaluating string representations of python literals
import re
import numpy as np
import sys
import os
import pandas as pd
import json
from collections import Counter
import logging # For better logging
import matplotlib.pyplot as plt
import pandas as pd
import json
from collections import defaultdict
import ast
import time
from tqdm import tqdm
import os
import seaborn as sns
notebook_dir = os.getcwd() # current dir
base_path = os.path.join(notebook_dir, '..')
package_dir = os.path.abspath(base_path) # VeritasLLM/veritasllm/
print(base_path)
print(package_dir)
if package_dir not in sys.path:
    sys.path.insert(0, package_dir)
from utils import transform_to_nested_aspect_rules_dict
from data import get_data_fashion,CORE_ASPECTS_LIST, global_ums_definitions_and_examples
from notebooks.notebook_utils import *

# =========================================================================
# ===                  PART 0: LLM SIMULATION SETUP                     ===
# =========================================================================
# This section simulates your vLLM environment so the script can run anywhere.
# In your real environment, you would replace this with your actual imports.

class MockSamplingParams:
    def __init__(self, max_tokens, temperature): self.max_tokens, self.temperature = max_tokens, temperature
class MockTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return f"System: {messages[0]['content']}\nUser: {messages[1]['content']}"
class MockLLM:
    def generate(self, prompts, sampling_params, use_tqdm=False):
        class MockOutput:
            def __init__(self, text): self.text = text
        class MockRequestOutput:
            def __init__(self, text): self.outputs = [MockOutput(text)]
        
        prompt_text = prompts[0]
        
        # --- NEW GENERALIZED SIMULATION LOGIC ---
        
        response_text = "no" # Default to 'no'

        try:
            # Step 1: Extract aspect, ground truth, and predicted value from the prompt string
            aspect_match = re.search(r"Aspect: '([^']*)'", prompt_text)
            gt_match = re.search(r"Ground Truth: '([^']*)'", prompt_text)
            pred_match = re.search(r"Predicted: '([^']*)'", prompt_text)

            if gt_match and pred_match and aspect_match:
                aspect = aspect_match.group(1).lower()
                gt_value = gt_match.group(1)
                pred_value = pred_match.group(1)

                # Rule 1: Check for semantic equivalence for 'Department'
                if 'department' in aspect:
                    if 'men' in gt_value.lower() and 'men' in pred_value.lower():
                        response_text = "yes"
                
                # Rule 2: Check for high string similarity for other aspects
                # This simulates an LLM's ability to see that "Nike Air Force 1" is very similar to
                # "Air Force 1" when the brand is already known.
                # We use a lower threshold for the mock LLM to be more generous, like a real LLM would.
                elif flexible_jaccard_similarity(gt_value, pred_value) >= 0.5:
                     response_text = "yes"
        
        except Exception as e:
            # In case of any parsing error, just default to "no"
            print(f"Error in MockLLM parsing: {e}")
            response_text = "no"
            
        return [MockRequestOutput(response_text)]

        
def get_llm(model_path, **kwargs):
    print(f"--- SIMULATING LLM LOADING FROM: {model_path} ---")
    return MockLLM(), MockTokenizer()

# =========================================================================
# ===                  PART 1: DATA PREPARATION & SETUP                 ===
# =========================================================================


def prepare_real_data_from_source(base_dir, human_label_path):
    """
    Reads and merges the user's actual project output files to create a unified DataFrame.
    """
    
    all_files = os.listdir(base_dir)

    # Match all feedback and refine files (sorted by step number)
    feedback_files = sorted(
        [f for f in all_files if re.match(r'sr_feedback_attempt_\d+\.csv', f)],
        key=lambda x: int(re.findall(r'\d+', x)[0])
    )
    refine_files = sorted(
        [f for f in all_files if re.match(r'sr_refine_attempt_\d+\.csv', f)],
        key=lambda x: int(re.findall(r'\d+', x)[0])
    )

    
    
    
    print(f"--- Preparing real data from source directory: {base_dir} ---")
    final_file = os.path.join(base_dir, 'sr_final.csv')
    initial_file = os.path.join(base_dir, 'sr_step3_initial_output.csv')

    if not all(os.path.exists(f) for f in [final_file, initial_file, human_label_path]):
        raise FileNotFoundError("One or more required data files are missing. Please check paths.")

    df_final = pd.read_csv(final_file)
    df_initial = pd.read_csv(initial_file)
    df_human_labels = pd.read_csv(human_label_path)

    # We only need the key and the initial output from the initial file
    
    key_cols = ["ITEM_ID", "title", "seller_aspects", "category_name", "CATEG_ID"]
    
    # Merge final and initial outputs
    df_final = pd.merge(df_final, df_initial, on=key_cols, how="left", validate="one_to_one")


    # Merge all feedback and refine steps
    for file_name in feedback_files + refine_files:
        file_path = os.path.join(base_dir, file_name)
        df_extra = pd.read_csv(file_path)
    
        # Check if row count matches
        if len(df_extra) != len(df_final):
            raise ValueError(f"{file_name} has {len(df_extra)} rows, but sr_final has {len(df_final)} rows.")
    
        # Drop columns that already exist in df_final
        overlapping_cols = [col for col in df_extra.columns if col in df_final.columns]
        if overlapping_cols:
            print(f"⚠️ Skipping overlapping columns from {file_name}: {overlapping_cols}")
            df_extra = df_extra.drop(columns=overlapping_cols)
    
        # Concatenate remaining columns
        df_final = pd.concat([df_final, df_extra], axis=1)
    

    RAW_DATA_FILE_PATH=f"{base_path}/data/SAMP_ITEM_FASHION_CATG_TAG_DESC_SPEC_1_decoded.csv"
    ASPECTS_FILE_PATH=f"{base_path}/data/FASHION_CATG_FINAL.csv"
    print("-----print started-----")
    data_df, aspects_df = get_data_fashion(RAW_DATA_FILE_PATH, ASPECTS_FILE_PATH)
    aspect_definitions = transform_to_nested_aspect_rules_dict(aspects_df, category_name_col='CATEG_ID')
    # print(aspect_definitions[312])
    
    # df_full = pd.read_csv(os.path.join(base_dir, "sr_final_with_all_attempts.csv"))
    df_final['ums_def'] = df_final['CATEG_ID'].map(aspect_definitions)
    

    
    # Merge with human labels
    df_full = pd.merge(df_final, df_human_labels[['ITEM_ID', 'human_label']], on="ITEM_ID", how="inner")
    
    # Select only the necessary columns for our evaluation script
    eval_cols = ['human_label', "title", "seller_aspects", "category_name",'initial_generated_gs_json_output', 'final_self_refined_gs_json_output','analysis_output_attempt_1', 'feedback_output_attempt_1']
    df_prepared = df_full[eval_cols].copy()
    
    # Take a sample for the demonstration
    # df_sample = df_prepared.head(num_samples)
    # df_sample = df_prepared.copy()
    print(f"Successfully prepared and sampled {len(df_prepared)} rows of real data.")
    return df_prepared

def save_dataframe_to_pickle(df, file_path):
    """
    The function `save_dataframe_to_pickle` saves a DataFrame to a pickle file.

    :param df: The `df` parameter in the `save_dataframe_to_pickle` function is typically a pandas
    DataFrame that you want to save to a pickle file
    :param file_path: The `file_path` parameter in the `save_dataframe_to_pickle` function is the path
    where you want to save the DataFrame in pickle format. It should be a string that specifies the
    location and name of the file where the DataFrame will be saved. For example, it could be something
    like "data.pkl"
    """
    df.to_pickle(file_path)
    print(f"DataFrame saved to {file_path}")


def create_sample_csv_from_df(df, file_path="sample_evaluation_data.csv"):
    """Saves the prepared DataFrame to a self-contained CSV file."""
    df.to_csv(file_path, index=False)
    print(f"Sample data saved to '{file_path}'")
    return file_path


# =========================================================================
# ===               PART 2: STANDARDIZATION & HELPERS                 ===
# =========================================================================

def standardize_human_label(data_input) -> dict:
    label_list = None
    if isinstance(data_input, str):
        try: label_list = ast.literal_eval(data_input)
        except (ValueError, SyntaxError): return {}
    elif isinstance(data_input, list):
        label_list = data_input
    if not isinstance(label_list, list): return {}
    standard_dict = defaultdict(list)
    for item in label_list:
        if isinstance(item, dict) and 'aspect_name' in item and 'aspect_value' in item:
            value = str(item['aspect_value']).strip()
            if value:
                if item['aspect_name'] == 'Department' and value.lower() in ['mens', "men's"]:
                    value = 'Men'
                standard_dict[item['aspect_name']].append(value)
    return dict(standard_dict)

def standardize_agent_output(agent_json_str: str) -> dict:
    if not isinstance(agent_json_str, str) or not agent_json_str.strip(): return {}
    try: data = json.loads(agent_json_str)
    except (json.JSONDecodeError, TypeError): return {}
    if not isinstance(data, dict): return {}
    standard_dict = {}
    for key, value in data.items():
        if not value: standard_dict[key] = []
        elif isinstance(value, list): standard_dict[key] = [str(v).strip() for v in value if str(v).strip()]
        elif isinstance(value, str): standard_dict[key] = [v.strip() for v in value.split(',') if v.strip()]
        else: standard_dict[key] = [str(value).strip()]
    return standard_dict

def flexible_jaccard_similarity(s1, s2):
    """
    Calculates Jaccard similarity. Crucially, it handles cases where one string
    is a subset of the other, which is common in model predictions.
    e.g., "Air Force 1" and "Pendleton Air Force 1 By You" should be a strong match.
    """
    if not isinstance(s1, str) or not isinstance(s2, str): return 0.0
    a = set(s1.lower().split())
    b = set(s2.lower().split())
    if not a and not b: return 1.0
    if not a or not b: return 0.0

    intersection = len(a.intersection(b))
    # Change the denominator to be the MINIMUM of the two set lengths.
    # This makes it a measure of "how much of the smaller string is contained in the larger one".
    denominator = min(len(a), len(b))
    
    return intersection / denominator if denominator > 0 else 0.0


# =========================================================================
# ===          PART 3: THE TWO METRIC CALCULATION ENGINES             ===
# =========================================================================

def run_llm_judge_evaluation_with_debugging(df, aspects_list, gt_col, initial_col, final_col, llm, tokenizer):
    """
    Runs the LLM evaluation and returns a DETAILED DataFrame with prompts and responses
    for easy debugging.
    """
    print("\n--- Running Evaluation with LLM as Judge (with Debugging) ---")
    
    # This list will store dictionaries, one for each row/aspect combination
    detailed_results = []

    system_template = "You are an attribute value judge. Does the predicted value match the ground truth value for the given aspect? Answer with only 'Yes' or 'No'."
    user_template = "Aspect: '{aspect}'\nGround Truth: '{gt_value}'\nPredicted: '{pred_value}'\n\nAnswer:"
    sampling_params = MockSamplingParams(max_tokens=5, temperature=0.0)
    memo_cache = {}

    for index, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating Rows"):
        
        for aspect in aspects_list:
            # --- Get data for this specific row and aspect ---
            gt_values = row[gt_col].get(aspect, [])
            # if not gt_values:
            #     continue
            pred_values_initial = row[initial_col].get(aspect, [])
            pred_values_final = row[final_col].get(aspect, [])

            # --- Evaluate Initial Model ---
            hit_initial = "N/A"
            prompt_initial = "N/A"
            response_initial = "N/A"
            if gt_values and pred_values_initial:
                # We only need one hit to count as a match
                if set(gt_values) == set(pred_values_initial):
                    hit_initial = "Yes"
                    prompt_initial = "Exact match, no LLM call needed."
                    response_initial = "N/A"
                else:
                    hit_found = False
                    for gt in gt_values:
                        for pred in pred_values_initial:
                            cache_key = (gt, pred, aspect)
                            if cache_key in memo_cache:
                                result, response = memo_cache[cache_key]
                            else:
                                messages = [{"role": "system", "content": system_template}, {"role": "user", "content": user_template.format(aspect=aspect, gt_value=gt, pred_value=pred)}]
                                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                                prompt_initial = prompt # Store the last prompt for debugging
                                try:
                                    outputs = llm.generate([prompt], sampling_params, use_tqdm=False)
                                    response = outputs[0].outputs[0].text.strip()
                                    result = response.lower().startswith("yes")
                                except Exception:
                                    response, result = "ERROR", False
                                memo_cache[cache_key] = (result, response)
                            
                            response_initial = response # Store the last response
                            if result:
                                hit_found = True
                                break
                        if hit_found:
                            break
                    hit_initial = "Yes" if hit_found else "No"
            
            # --- Evaluate Final Model (similar logic) ---
            hit_final = "N/A"
            prompt_final = "N/A"
            response_final = "N/A"
            if gt_values and pred_values_final:
                hit_found = False
                for gt in gt_values:
                    for pred in pred_values_final:
                        cache_key = (gt, pred, aspect)
                        if cache_key in memo_cache:
                            result, response = memo_cache[cache_key]
                        else:
                            messages = [{"role": "system", "content": system_template}, {"role": "user", "content": user_template.format(aspect=aspect, gt_value=gt, pred_value=pred)}]
                            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                            prompt_final = prompt
                            try:
                                outputs = llm.generate([prompt], sampling_params, use_tqdm=False)
                                response = outputs[0].outputs[0].text.strip()
                                result = response.lower().startswith("yes")
                            except Exception:
                                response, result = "ERROR", False
                            memo_cache[cache_key] = (result, response)
                        
                        response_final = response
                        if result:
                            hit_found = True
                            break
                    if hit_found:
                        break
                hit_final = "Yes" if hit_found else "No"

            
            # --- Determine Classification for Initial Model ---
            gt_exists = len(gt_values) > 0
            pred_exists_i = len(pred_values_initial) > 0
            classification_i = "N/A"
            if gt_exists and pred_exists_i:
                classification_i = "TP" if hit_initial == "Yes" else "FP"
            elif gt_exists and not pred_exists_i:
                classification_i = "FN"
            elif not gt_exists and pred_exists_i:
                classification_i = "FP"
            elif not gt_exists and not pred_exists_i:
                classification_i = "TN"

            # --- Determine Classification for Final Model ---
            pred_exists_f = len(pred_values_final) > 0
            classification_f = "N/A"
            if gt_exists and pred_exists_f:
                classification_f = "TP" if hit_final == "Yes" else "FP"
            elif gt_exists and not pred_exists_f:
                classification_f = "FN"
            elif not gt_exists and pred_exists_f:
                classification_f = "FP"
            elif not gt_exists and not pred_exists_f:
                classification_f = "TN"
            # ========================= END OF NEW CODE =========================
            
            
            # Append all the details for this row/aspect to our results list
            detailed_results.append({
                'row_index': index,
                'Aspect': aspect,
                'Ground_Truth': gt_values,
                'Initial_Pred': pred_values_initial,
                'Hit_Initial': hit_initial,
                'Initial_Classification': classification_i, # <-- NEW
                'Ground_Truth2': gt_values,
                'Final_Pred': pred_values_final,
                'Hit_Final': hit_final,
                'Final_Classification': classification_f,   # <-- NEW
                'LLM_Prompt_Initial': prompt_initial,
                'LLM_Response_Initial': response_initial,
                'LLM_Prompt_Final': prompt_final,
                'LLM_Response_Final': response_final
            })
    
    return pd.DataFrame(detailed_results)


def calculate_metrics_from_detailed_df(detailed_df):
    """
    Takes the detailed debug dataframe (which now has classification columns)
    and calculates final precision/recall. This function is now much simpler.
    """
    # Aggregate by Aspect and count the classifications
    grouped = detailed_df.groupby('Aspect')
    
    def agg_metrics(group):
        # Use Counter for safe counting of TP, FP, FN
        counts_i = Counter(group['Initial_Classification'])
        counts_f = Counter(group['Final_Classification'])
        
        tp_i, fp_i, fn_i = counts_i['TP'], counts_i['FP'], counts_i['FN']
        tp_f, fp_f, fn_f = counts_f['TP'], counts_f['FP'], counts_f['FN']
        
        pi = tp_i / (tp_i + fp_i) if (tp_i + fp_i) > 0 else 0.0
        ri = tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0
        pf = tp_f / (tp_f + fp_f) if (tp_f + fp_f) > 0 else 0.0
        rf = tp_f / (tp_f + fn_f) if (tp_f + fn_f) > 0 else 0.0
        
        return pd.Series({
            'Precision_Initial': pi, 'Recall_Initial': ri,
            'Precision_Final': pf, 'Recall_Final': rf
        })

    metrics_summary = grouped.apply(agg_metrics).reset_index()
    return metrics_summary


def create_counts_summary_table(detailed_df, aspects_list):
    """
    Creates a summary table with the total TP, FP, FN, and TN counts for each model.
    """
    summary_list = []
    for aspect in aspects_list:
        # Filter the detailed df for the current aspect
        aspect_df = detailed_df[detailed_df['Aspect'] == aspect]
        
        # Get the counts for the initial model
        counts_i = Counter(aspect_df['Initial_Classification'])
        tp_i, fp_i, fn_i, tn_i = counts_i.get('TP', 0), counts_i.get('FP', 0), counts_i.get('FN', 0), counts_i.get('TN', 0)
        
        # Get the counts for the final model
        counts_f = Counter(aspect_df['Final_Classification'])
        tp_f, fp_f, fn_f, tn_f = counts_f.get('TP', 0), counts_f.get('FP', 0), counts_f.get('FN', 0), counts_f.get('TN', 0)
        
        summary_list.append({
            'Aspect': aspect,
            'TP_Initial': tp_i, 'FP_Initial': fp_i, 'FN_Initial': fn_i, 'TN_Initial': tn_i,
            'TP_Final': tp_f, 'FP_Final': fp_f, 'FN_Final': fn_f, 'TN_Final': tn_f,
        })
    
    return pd.DataFrame(summary_list)



# =========================================================================
# ===                   PART 4: MAIN EXECUTION FUNCTION                 ===
# =========================================================================

def create_counts_summary_table(detailed_df, aspects_list):
    """
    Creates a summary table with the total TP, FP, FN, and TN counts for each model.
    """
    summary_list = []
    for aspect in aspects_list:
        aspect_df = detailed_df[detailed_df['Aspect'] == aspect]
        counts_i = Counter(aspect_df['Initial_Classification'])
        counts_f = Counter(aspect_df['Final_Classification'])
        summary_list.append({
            'Aspect': aspect,
            'TP_Initial': counts_i.get('TP', 0), 'FP_Initial': counts_i.get('FP', 0), 
            'FN_Initial': counts_i.get('FN', 0), 'TN_Initial': counts_i.get('TN', 0),
            'TP_Final': counts_f.get('TP', 0), 'FP_Final': counts_f.get('FP', 0), 
            'FN_Final': counts_f.get('FN', 0), 'TN_Final': counts_f.get('TN', 0),
        })
    return pd.DataFrame(summary_list)

def find_improvement_cases(detailed_df, df_original, improvement_type='TP'):
    """
    Finds and formats examples where the final model improved over the initial model.
    
    Args:
        detailed_df (pd.DataFrame): The long-format df with per-row, per-aspect classifications.
        df_original (pd.DataFrame): The original dataframe with ITEM_ID and other context.
        improvement_type (str): Either 'TP' or 'TN'.
    """
    if improvement_type == 'TP':
        # Condition: Initial was wrong (FP or FN), Final is correct (TP)
        condition = (
            detailed_df['Initial_Classification'].isin(['FP', 'FN']) &
            (detailed_df['Final_Classification'] == 'TP')
        )
    elif improvement_type == 'TN':
        # Condition: Initial was hallucinating (FP), Final is correctly silent (TN)
        condition = (
            (detailed_df['Initial_Classification'] == 'FP') &
            (detailed_df['Final_Classification'] == 'TN')
        )
    else:
        return pd.DataFrame()

    improvement_indices = detailed_df[condition]
    
    if improvement_indices.empty:
        print(f"No cases of '{improvement_type}' improvement found.")
        return pd.DataFrame()
        
    # Get the original row data for context
    improvement_examples = pd.merge(
        improvement_indices,
        df_original.reset_index().rename(columns={'index': 'row_index'}),
        on='row_index'
    )

    print(df_original.info())
    print(improvement_indices.info())
    # Select and rename columns for a clean output table
    output_cols = {
        'row_index': 'Row_Index',
        'ITEM_ID': 'ITEM_ID',
        "title": "Title", 
        "seller_aspects":"seller tags", 
        "category_name": "Categ_Name",
        'description': 'desc',
        'Aspect': 'Aspect',
        'Ground_Truth': 'Ground_Truth',
        'initial_generated_gs_json_output': 'Initial_Full_JSON',
        'Initial_Pred': 'Initial_Value_for_Aspect',
        'Initial_Classification': 'Initial_Classification',
        'final_self_refined_gs_json_output': 'Final_Full_JSON',
        'Final_Pred': 'Final_Value_for_Aspect',
        'Final_Classification': 'Final_Classification',
        'analysis_output_attempt_1': 'LLM_Analysis_Feedback', # The detailed critique
        'feedback_output_attempt_1': 'LLM_Actionable_Advice' # The synthesized summary
    }
    
    # Filter for columns that actually exist
    final_cols = [col for col in output_cols.keys() if col in improvement_examples.columns]
    
    return improvement_examples[final_cols].rename(columns=output_cols)


# =========================================================================
# ===                   PART 4: MAIN EXECUTION FUNCTION                 ===
# =========================================================================
# def main():
#     # ... (Step 0, 1, 2: Prepare data, Load LLM, Standardize - same as before)
#     # The result of these steps is the DataFrame `df`.
    
#     # --- Step 3: Generate the detailed classification DataFrame ---
#     # This function needs to be defined as in the previous answers
#     detailed_df = run_evaluation_with_detailed_classification(
#         df, CORE_ASPECTS_LIST, 'human_core', 'initial_core', 'final_core', llm, tokenizer
#     )
    
    



def main():
    """Main function to orchestrate the entire script."""
    # Step 0: Create and load the data
    # This ensures the script is self-contained.
    
    categ_name = "SNEAKER"
    base_dir = f'/data/ebay-slc-h200/notebooks/zzhang12/VeritasLLM/veritasllm/temp/self_refine/{categ_name}/seller_tags_ums_def_ums_exps_des/20250711_201059_Llama-3.3-70B-Instruct'
    dir_path = "/data/ebay-slc-h200/notebooks/zzhang12/VeritasLLM/veritasllm/data"
    sample_path = os.path.join(dir_path, f"SAMP_ITEM_{categ_name}_CATG_TAG_DESC_SPEC_1_decoded_lt5000_139y.csv")
    # sneaker_df = pd.read_csv(sample_path)
    
    df = prepare_real_data_from_source(base_dir, sample_path)
    # df = pd.read_csv(csv_file_path)
    # print(df.info())
    # Step 1: Load your LLM
    # In your real environment, update this path.
    MODEL_PATH="/data/ebay-slc-h200/notebooks/zzhang12/model_cache/meta-llama--Llama-3.3-70B-Instruct"
    llm, tokenizer = get_llm(MODEL_PATH)

    # Step 2: Standardize all data columns
    print("\nStandardizing data formats...")
    df['human_core'] = df['human_label'].apply(standardize_human_label)
    df['initial_core'] = df['initial_generated_gs_json_output'].apply(standardize_agent_output)
    df['final_core'] = df['final_self_refined_gs_json_output'].apply(standardize_agent_output)
    print("Standardization complete.")

    # # Step 3: Run both evaluation methods
    # soft_match_results = run_soft_match_evaluation(
    #     df, CORE_ASPECTS_LIST, 'human_core', 'initial_core', 'final_core'
    # )
    # llm_judge_results = run_llm_judge_evaluation(
    #     df, CORE_ASPECTS_LIST, 'human_core', 'initial_core', 'final_core', llm, tokenizer
    # )

    detailed_df = run_llm_judge_evaluation_with_debugging(
        df, CORE_ASPECTS_LIST, 'human_core', 'initial_core', 'final_core', llm, tokenizer
    )

    # Save the detailed results to a CSV for manual inspection
    detailed_csv_path = "llm_judge_detailed_results.csv"
    
    
    detailed_df.to_csv(detailed_csv_path, index=False)

    # summary_metrics = calculate_metrics_from_detailed_df(detailed_df)


    # --- Step 4: Calculate the two summary tables ---
    summary_metrics = calculate_metrics_from_detailed_df(detailed_df)
    counts_summary = create_counts_summary_table(detailed_df, CORE_ASPECTS_LIST)
    
    # --- Step 5: Find the improvement cases ---
    tp_improvements_df = find_improvement_cases(detailed_df, df, improvement_type='TP')
    tn_improvements_df = find_improvement_cases(detailed_df, df, improvement_type='TN')

    # --- Step 6: Save all four tables to Excel files ---
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n--- Saving results to '{output_dir}' directory ---")

    # File 1: Summary Metrics (Precision/Recall and Raw Counts)
    summary_excel_path = os.path.join(output_dir, "evaluation_summary.xlsx")
    with pd.ExcelWriter(summary_excel_path, engine='openpyxl') as writer:
        summary_metrics.to_excel(writer, sheet_name='Precision_Recall_Summary', index=False)
        counts_summary.to_excel(writer, sheet_name='Raw_Counts_Summary', index=False)
    print(f"✅ Summary tables saved to '{summary_excel_path}'")

    # File 2: TP Improvement Examples -> Use CSV (.csv) for raw data analysis
    tp_csv_path = os.path.join(output_dir, "tp_improvement_examples.csv")
    tp_improvements_df.to_csv(tp_csv_path, index=False)
    print(f"✅ TP improvement examples (for analysis) saved to '{tp_csv_path}'")
    
    # File 3: TN Improvement Examples -> Use CSV (.csv) for raw data analysis
    tn_csv_path = os.path.join(output_dir, "tn_improvement_examples.csv")
    tn_improvements_df.to_csv(tn_csv_path, index=False)
    print(f"✅ TN improvement examples (for analysis) saved to '{tn_csv_path}'")
    
    
    # # File 2: TP Improvement Examples
    # tp_excel_path = os.path.join(output_dir, "tp_improvement_examples.xlsx")
    # tp_improvements_df.to_excel(tp_excel_path, index=False)
    # print(f"✅ TP improvement examples saved to '{tp_excel_path}'")
    
    # # File 3: TN Improvement Examples
    # tn_excel_path = os.path.join(output_dir, "tn_improvement_examples.xlsx")
    # tn_improvements_df.to_excel(tn_excel_path, index=False)
    # print(f"✅ TN improvement examples saved to '{tn_excel_path}'")

    # aspects_to_debug_tp = ['Department'] # You can add more here if needed
    # for aspect in aspects_to_debug_tp:
    #     degradation_cases = detailed_df[
    #         (detailed_df['Aspect'] == aspect) &
    #         (detailed_df['Initial_Classification'] == 'TP') &
    #         (detailed_df['Final_Classification'] != 'TP')
    #     ]
        
    #     print(f"\n--- Debugging TP->FP/FN for Aspect: '{aspect}' ---")
    #     if not degradation_cases.empty:
    #         print(f"Found {len(degradation_cases)} cases where a TP became incorrect:")
    #         for _, row in degradation_cases.iterrows():
    #             print(f"  - Row Index {row['row_index']}:")
    #             print(f"    Ground Truth: {row['Ground_Truth']}")
    #             print(f"    Initial Pred (TP): {row['Initial_Pred']}")
    #             print(f"    Final Pred ({row['Final_Classification']}): {row['Final_Pred']}")
    #     else:
    #         print("No TP->FP/FN degradation cases found for this aspect.")

    # # ========================== NEW DEBUGGING BLOCK (TN -> FP) ==========================
    
    # # --- DEBUG 2: TN -> FP (Model starts hallucinating where it shouldn't) ---
    # aspects_to_debug_tn = ['Performance/Activity']
    # for aspect in aspects_to_debug_tn:
    #     # Find cases where the initial model was correct (TN) but the final was not (FP)
    #     degradation_cases_tn = detailed_df[
    #         (detailed_df['Aspect'] == aspect) &
    #         (detailed_df['Initial_Classification'] == 'TN') &
    #         (detailed_df['Final_Classification'] == 'FP')
    #     ]
        
    #     print(f"\n--- Debugging TN->FP for Aspect: '{aspect}' ---")
    #     if not degradation_cases_tn.empty:
    #         print(f"Found {len(degradation_cases_tn)} cases where a TN became an FP (model started hallucinating):")
    #         for _, row in degradation_cases_tn.iterrows():
    #             print(f"  - Row Index {row['row_index']}:")
    #             # Ground truth should be empty for a TN
    #             print(f"    Ground Truth: {row['Ground_Truth']}") 
    #             # Initial pred should also be empty
    #             print(f"    Initial Pred (TN): {row['Initial_Pred']}")
    #             # Final pred is the hallucinated value
    #             print(f"    Final Pred (FP): {row['Final_Pred']}")
    #     else:
    #         print("No TN->FP degradation cases found for this aspect.")
    # ======================== END OF NEW DEBUGGING BLOCK ========================


    # --- Step 5: Create and Display the Final Summary Tables ---
    
    # Table 1: Precision and Recall Summary
    print("\n\n" + "="*60)
    print("             FINAL METRICS SUMMARY (PRECISION/RECALL)")
    print("="*60)
    print(summary_metrics.to_markdown(index=False))

    # Table 2: Raw TP/FP/FN/TN Counts Summary
    counts_summary_df = create_counts_summary_table(detailed_df, CORE_ASPECTS_LIST)
    print("\n\n" + "="*60)
    print("             FINAL METRICS SUMMARY (RAW COUNTS)")
    print("="*60)
    print(counts_summary_df.to_markdown(index=False))

    
    
    # # Step 4: Display the final comparison tables
    # print("\n\n" + "="*60)
    # print("             FINAL METRICS COMPARISON RESULTS")
    # print("="*60)

    # print("\n>>> RESULTS FROM SOFT MATCHING (JACCARD SIMILARITY) <<<\n")
    # print(soft_match_results.to_markdown(index=False))

    # print("\n\n>>> RESULTS FROM LLM AS JUDGE <<<\n")
    # print(llm_judge_results.to_markdown(index=False))
    
    # Clean up the sample file


    
    
if __name__ == "__main__":
    main()