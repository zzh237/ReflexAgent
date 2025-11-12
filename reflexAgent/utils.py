import pandas as pd
import json
from prompt import get_prompt_for_llm, get_user_message, load_prompt_from_file,get_multimodal_prompt_for_llm
import random
import logging
import re
from collections import defaultdict
from data import CORE_ASPECTS_LIST, global_ums_definitions_and_examples


logger = logging.getLogger("self-refine")
if not logger.hasHandlers():  
    handler = logging.StreamHandler()
    formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', "%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def generate_prompts(data_df, **kwargs):
    """
    The function `generate_prompts` takes a DataFrame and additional keyword arguments to generate
    prompts based on the data and specified parameters.

    :param data_df: `data_df` is a pandas DataFrame containing the data from which prompts will be
    generated
    :return: The function `generate_prompts` returns the input `data_df` DataFrame with an additional
    column containing the generated prompts based on the provided input data and keyword arguments.
    """

    prompts = []
    categs_aspects_with_defitions = kwargs["aspects_with_definitions"] 
    data_type = kwargs["data_type"]
    include_seller_tags = "seller_tags" in data_type
    include_des = "des" in data_type
    include_ums_def = "ums_def" in data_type
    include_ums_exps = "ums_exps" in data_type
    include_images = "images" in data_type

    for index, row in data_df.iterrows():
        title = row["title"]
        # categ = kwargs["category_name"]
        categ = row["category_name"]
        categ_id = row["CATEG_ID"]
        # print("categ_id is", categ_id)
        description = row.get("description", "") if include_des else None
        seller_aspects = row.get("seller_aspects", None) if include_seller_tags else None 
        image_url = row.get("Zoomed_GALLERY_URL", "") if include_images else None
        print(f"image_url is {image_url}")
        if categs_aspects_with_defitions:
            # aspects_with_defitions = categs_aspects_with_defitions[categ_id] # we get {"brand":("def",[va1,va2,...])}
            tag_mlt_val_yn_str = str(row.get("TAG_MLT_VAL_YN", "")) 
            aspects_with_defitions = categs_aspects_with_defitions.get(categ_id, {})
            aspects_for_prompt_str = format_aspect_definitions_with_rules_and_examples(aspects_with_defitions, 
                                                                                    tag_mlt_val_yn_str, 
                                                                                    include_ums_def=include_ums_def,
                                                                                    include_ums_exps=include_ums_exps)
            aspect_rules_only_str = format_aspect_multivalue_rules_only(
                aspects_with_defitions,
                tag_mlt_val_yn_str)
        else:
            aspects_for_prompt_str = None 
            aspect_rules_only_str = None 

        if kwargs["previous_step_output_column"]:
            raw_output_text = row[kwargs["previous_step_output_column"]]
        else:
            raw_output_text = None
        
        if kwargs["previous_step_source_column"]:
            raw_source_text = row[kwargs["previous_step_source_column"]]
        else:
            raw_source_text = None
        

        system_prompt = load_prompt_from_file(kwargs["system_prompt_file_path"])
        user_message = get_user_message(
            title=title,
            description=description,
            category=categ,
            seller_aspects=seller_aspects, 
            variation_traits=None,
            raw_output_text=raw_output_text,
            raw_source_text=raw_source_text,
            user_prompt_file_path=kwargs["user_prompt_file_path"],
            step=kwargs["step"],
            aspects_with_definitions=aspects_for_prompt_str,
            aspect_rules_only=aspect_rules_only_str
        )
        if include_images and image_url and image_url.strip():
            logger.info(f"Generating multimodal prompt for row {index} with image.")
            generated_prompt = get_multimodal_prompt_for_llm(
                system_prompt=system_prompt,
                user_message=user_message,
                image_url=image_url
            )
        else:    
            generated_prompt = get_prompt_for_llm(
                system_prompt, user_message, kwargs["tokenizer"]
            )
        prompts.append(generated_prompt)

    data_df[kwargs["prompt_column_name"]] = prompts
    return data_df


def save_dataframe_to_json(df, file_path):
    """
    The function `save_dataframe_to_json` saves a DataFrame to a JSON file with records oriented format.

    :param df: The `df` parameter in the `save_dataframe_to_json` function is typically a pandas
    DataFrame that you want to save to a JSON file
    :param file_path: The `file_path` parameter in the `save_dataframe_to_json` function is the path
    where you want to save the DataFrame in JSON format. It should be a string that specifies the
    location and name of the file where the DataFrame will be saved. For example, it could be something
    like "data
    """
    df.to_json(file_path, orient="records", lines=True)
    print(f"DataFrame saved to {file_path}")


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

def get_aspect_definitions(aspects_df):
    """
    The function `get_aspect_definitions` takes a DataFrame containing aspect names and their
    definitions, and returns a dictionary mapping aspect names to their definitions.

    :param aspects_df: The `get_aspect_definitions` function takes a DataFrame `aspects_df` as input,
    which is expected to have columns "Aspect Name" and "Definition". The function then creates a
    dictionary where the "Aspect Name" values are the keys and the "Definition" values are the
    corresponding dictionary values
    :return: The function `get_aspect_definitions` is returning a dictionary where the keys are the
    "Aspect Name" column values from the `aspects_df` DataFrame and the values are the corresponding
    "Definition" column values from the same DataFrame.
    """

    return dict(zip(aspects_df["Aspect Name"], aspects_df["Definition"]))



def transform_to_nested_aspect_rules_dict(df_input, 
                                        category_name_col='LEAF_CATEG_NAME', 
                                        tag_def_examples_col='TAG_DEF_EXAMPLES',
                                        include_ums_def=True, 
                                        include_ums_exps=True): 
    """
    Transforms the input DataFrame into a nested dictionary.
    Outer keys are category names, inner keys are aspect names.
    The value for each aspect name depends on the 'include_ums_exps' flag.

    Args:
        df_input (pd.DataFrame): DataFrame with category_name_col and tag_def_examples_col.
        category_name_col (str): Column name for leaf category name.
        tag_def_examples_col (str): Column name for "TAG_NAME ::: [DEFINITION, EXAMPLES]" string.
        include_ums_exps (bool): Flag. If False, values are only definitions (str).
                         If True, values are tuples of (definition_str, examples_list).

    Returns:
        dict: The transformed nested dictionary.
              Returns an empty dictionary if input is invalid or errors occur.
    """
   
    if not isinstance(df_input, pd.DataFrame) or df_input.empty:
        print("Input is not a valid or non-empty DataFrame.")
        return {}
    
    required_cols = [category_name_col, tag_def_examples_col] # Check for these two essential columns
    for col in required_cols:
        if col not in df_input.columns:
            print(f"Error: DataFrame must contain '{col}' column.")
            return {}

    global_default_definitions = global_ums_definitions_and_examples
    final_nested_dict = {}
    # core_aspects = ["Brand", "Model", "Product Line", "Department", "Material"]
    core_aspects = CORE_ASPECTS_LIST
    for index, row in df_input.iterrows():
        category_name = row[category_name_col]
        tag_def_examples_str = row[tag_def_examples_col]

        if pd.isna(category_name) or pd.isna(tag_def_examples_str) or not str(tag_def_examples_str).strip():
            print(f"Skipping row {index} due to missing category name or empty tag definitions: CAT='{category_name}', TAG_DEF='{tag_def_examples_str}'")
            continue

        if category_name not in final_nested_dict:
            final_nested_dict[category_name] = {}

        aspect_rules_for_category_current_row = {} # Temporary dict for current row's aspects
        aspect_parts = str(tag_def_examples_str).split(' ;;; ')
        
        for aspect_part_str in aspect_parts:
            if ' ::: ' in aspect_part_str:
                tag_name_from_part = None # Initialize in case of parsing error before assignment
                try:
                    tag_name_from_part, def_ex_json_str = aspect_part_str.split(' ::: ', 1)
                    tag_name_from_part = tag_name_from_part.strip()
                    def_ex_list = json.loads(def_ex_json_str)

                    if isinstance(def_ex_list, list) and len(def_ex_list) == 2:
                        definition = str(def_ex_list[0]) if def_ex_list[0] is not None else ""
                        examples = def_ex_list[1] if isinstance(def_ex_list[1], list) else []

                        if include_ums_exps and isinstance(examples, list) and len(examples) > 10:
                            examples = random.sample(examples, 10)
                        if include_ums_exps: 
                            # If not include_ums_exps, store as a tuple (definition, examples_list)
                            aspect_rules_for_category_current_row[tag_name_from_part] = (definition, examples)
                        else: 
                            aspect_rules_for_category_current_row[tag_name_from_part] = definition
                    else: # Handle cases where the parsed list is not in the expected format
                        print(f"Warning: Malformed [def, ex] list for '{tag_name_from_part}' in category '{category_name}'. Assigning empty value.")
                        if include_ums_exps:
                            aspect_rules_for_category_current_row[tag_name_from_part] = ("", [])
                        else:
                            aspect_rules_for_category_current_row[tag_name_from_part] = ""
                except (json.JSONDecodeError, ValueError) as e:
                    if tag_name_from_part: # If we managed to parse the tag name
                        if include_ums_exps:
                            # Assign a tuple with an empty definition and empty examples list
                            aspect_rules_for_category_current_row[tag_name_from_part] = ("", [])
                        else:
                            # Assign an empty string for the definition
                            aspect_rules_for_category_current_row[tag_name_from_part] = ""
                    else: # If we couldn't even parse the tag name
                        print(f"Warning: Could not parse aspect part string in category '{category_name}': '{aspect_part_str}'")
                # =====================================================================
        final_nested_dict[category_name].update(aspect_rules_for_category_current_row)
        for core_aspect in core_aspects:
            if core_aspect not in final_nested_dict[category_name]:
                if core_aspect in global_default_definitions:
                    default_def = global_default_definitions[core_aspect]["definition"]
                    default_exs = global_default_definitions[core_aspect]["examples"]
                    if include_ums_exps:
                        final_nested_dict[category_name][core_aspect] = (default_def, default_exs)
                    else:
                        final_nested_dict[category_name][core_aspect] = default_def
                else:
                    if include_ums_exps:
                        final_nested_dict[category_name][core_aspect] = ("", [])
                    else:
                        final_nested_dict[category_name][core_aspect] = ""
    
    print(f"Transformation complete. Created nested dictionary with {len(final_nested_dict)} categories.")
    return final_nested_dict



def format_aspect_definitions_with_examples(aspect_rules_for_category, tag_mlt_val_yn_str, include_ums_exps=True):
    """
    Formats aspect definitions with their multi-value rules for the prompt.
    Example output: "Brand (N): Definition for Brand\nMaterial (Y): Definition for Material"
    """
    if not aspect_rules_for_category:
        return "{}" # Return empty dict string if no rules
    formatted_lines = []
    for aspect, def_and_examples in aspect_rules_for_category.items():
        if not include_ums_exps:
            formatted_lines.append(f"{aspect}: {def_and_examples}") 
        else:
            definition_str = ""
            examples_list = []

            if isinstance(def_and_examples, tuple) and len(def_and_examples) == 2:
                definition_str = str(def_and_examples[0]) if def_and_examples[0] is not None else ""
                examples_list = def_and_examples[1] if isinstance(def_and_examples[1], list) else []
            elif isinstance(def_and_examples, str): # Fallback if only definition string was passed
                definition_str = def_and_examples
            else: # Handle unexpected format
                definition_str = "Error: UMS definition format unexpected."

            line = f"{aspect}: {definition_str}"
            if examples_list: # Only add examples if they exist
                # Limit the number of examples shown in prompt to avoid excessive length
                examples_to_show = examples_list[:5] # Show up to 5 examples
                line += f" Common examples: {examples_to_show}"
            formatted_lines.append(line)
    
    return "\n".join(formatted_lines)


def format_aspect_multivalue_rules_only(aspect_rules_for_category, tag_mlt_val_yn_str):
    """
    Formats a simple list of aspects and their multi-value rules for a prompt,
    using explicit "Single Value" / "Multiple Values" text for maximum clarity.
    
    Example Output:
    Brand (Single Value)
    Material (Multiple Values)
    Department (Single Value)
    ...
    """
    if not aspect_rules_for_category:
        return ""

    # Parse the TAG_MLT_VAL_YN string to get the rules
    mlt_val_rules = {}
    if isinstance(tag_mlt_val_yn_str, str) and tag_mlt_val_yn_str:
        pairs = tag_mlt_val_yn_str.split(' ;;; ')
        for pair in pairs:
            if ' ::: ' in pair:
                key, val = pair.split(' ::: ', 1)
                mlt_val_rules[key.strip()] = val.strip().upper() # Use .upper() for robust matching

    formatted_lines = []
    # We iterate through the keys of the aspect_rules_for_category dictionary
    # to ensure we only list the aspects relevant to the current category.
    for aspect in aspect_rules_for_category.keys():
        rule_code = mlt_val_rules.get(aspect, "N") # Default to 'N'
        if rule_code == "Y":
            rule_text = "Multiple Values"
        else:
            rule_text = "Single Value" # Default for 'N' or any other case
        
        formatted_lines.append(f"{aspect} ({rule_text})")
    return "\n".join(formatted_lines)




def format_aspect_definitions_with_rules_and_examples(aspect_rules_for_category, tag_mlt_val_yn_str, include_ums_def=True, include_ums_exps=True):
    """
    Formats aspect definitions with their multi-value rules for the prompt.
    Example output: "Brand (N): Definition for Brand\nMaterial (Y): Definition for Material"
    """
    if not aspect_rules_for_category:
        return "{}" # Return empty dict string if no rules

    # Parse TAG_MLT_VAL_YN string (e.g., "Brand ::: N ;;; Model ::: N ;;; Material ::: Y")
    mlt_val_rules = {}
    if isinstance(tag_mlt_val_yn_str, str) and tag_mlt_val_yn_str:
        pairs = tag_mlt_val_yn_str.split(' ;;; ')
        for pair in pairs:
            if ' ::: ' in pair:
                key, val = pair.split(' ::: ', 1)
                mlt_val_rules[key.strip()] = val.strip()
    
    formatted_lines = []
    for aspect, def_and_examples in aspect_rules_for_category.items():
        rule = mlt_val_rules.get(aspect, "N") # Default to 'N' if not specified
        # Assuming definition is already a string from transform_to_nested_aspect_rules_dict(include_ums_exps=True)
        if not include_ums_exps:
            formatted_lines.append(f"{aspect} ({rule}): {def_and_examples}") 
        else:
            definition_str = ""
            examples_list = []

            if isinstance(def_and_examples, tuple) and len(def_and_examples) == 2:
                definition_str = str(def_and_examples[0]) if def_and_examples[0] is not None else ""
                examples_list = def_and_examples[1] if isinstance(def_and_examples[1], list) else []
            elif isinstance(def_and_examples, str): # Fallback if only definition string was passed
                definition_str = def_and_examples
            else: # Handle unexpected format
                definition_str = "Error: UMS definition format unexpected."

            # line = f"{aspect} ({rule}): {definition_str}"
            line = f"{aspect} ({rule})"
        
            # Add the definition if include_ums_def is True
            if include_ums_def and definition_str:
                line += f": {definition_str}"
            elif include_ums_def and not definition_str: # If we should include def but it's empty
                line += ":" # Add colon for consistent formatting
            
            if examples_list: # Only add examples if they exist
                # Limit the number of examples shown in prompt to avoid excessive length
                if include_ums_def and definition_str:
                    line += "" # Use a period as a separator
                examples_to_show = examples_list[:8] # Show up to 8 examples
                line += f" Common examples: {examples_to_show}"
            formatted_lines.append(line)
    
    
    return "\n".join(formatted_lines)

INVALID_VALUES_SET = {
    "does not apply", 
    "n/a", 
    "not applicable", 
    "na",
    "none"
}

def is_value_invalid(value):
    """
    Checks if a given value is considered invalid (NaN, empty, or a placeholder like 'Does Not Apply').
    Performs a case-insensitive check for string values.
    """
    if pd.isna(value):
        return True
    if isinstance(value, str):
        # Check if the string is empty or a placeholder for invalid
        if value.strip() == "" or value.strip().lower() in INVALID_VALUES_SET:
            return True
    return False


def calculate_total_possible_score(data_row: pd.Series, aspect_name: str, current_category_definitions: dict) -> tuple[int, list[str]]:
    """
    Calculates the total possible score for a given item and aspect based on available evidence sources.
    It now considers placeholder strings like 'Does Not Apply' as empty/invalid.
    """
    available_sources = []
    
    # Base sources that are always considered
    available_sources.append("Title")
    available_sources.append("Common Sense/Inference")
    score = 2
    
    # Check for Description
    if not is_value_invalid(data_row.get("description")):
        score += 1
        available_sources.append("Description")

    # Check for relevant and valid Seller Aspects
    try:
        # Use a robust method to parse the string into a dict
        seller_aspects_dict = data_row.get("seller_aspects", "{}")
        if isinstance(seller_aspects_dict, dict):
            material_keys = {'Material', 'Fabric', 'Lining Material', 'Shell Material', 'Upper Material'} # Added 'Upper Material' 
            is_relevant = False
            relevant_value = None
            if aspect_name == 'Model':
                if 'Model' in seller_aspects_dict:
                    is_relevant = True
                    relevant_value = seller_aspects_dict['Model']
            elif aspect_name == 'Material':
                # Find the first relevant material key and get its value
                for key in material_keys:
                    if key in seller_aspects_dict:
                        is_relevant = True
                        relevant_value = seller_aspects_dict[key]
                        break  # Found one, stop looking
            elif aspect_name in seller_aspects_dict: # For other aspects (Brand, Department, etc.)
                # print(f"aspect_name_{aspect_name} is {seller_aspects_dict}")
                is_relevant = True
                relevant_value = seller_aspects_dict[aspect_name]
            
            #  Use the correct variable name 'is_relevant'
            # and check its value
            if is_relevant and not is_value_invalid(relevant_value):
                score += 1
                available_sources.append("Seller Aspects")
    except Exception as e:
        logger.error(f"Unexpected error while processing seller_aspects: {e}")
        pass
    if not is_value_invalid(data_row.get("category_name")):
        score += 1
        available_sources.append("Category")
        

    return score, available_sources


INVALID_VALUES_SET = {"does not apply", "n/a", "not applicable", "na", "none", "missing", "unknown"}
def is_value_invalid(value):
    if pd.isna(value): return True
    if isinstance(value, str):
        if value.strip() == "" or value.strip().lower() in INVALID_VALUES_SET:
            return True
    return False


def determine_attribute_status(
    current_value: str, 
    score: int, 
    total_score: int,
    sources_str: str # e.g., ['Title', 'Common Sense/Inference'] "Seller Aspects, Title"
) -> str:
    """
    Determines the final categorization for an attribute based on pre-calculated scores and conflict status.
    This function replaces the LLM's complex decision tree logic.
    """
    if is_value_invalid(current_value): # is_value_invalid is our helper function for "N/A", "", etc.
        return "MISSING"

    score_sources_list = [s.strip() for s in sources_str.split(',') if s.strip()] if isinstance(sources_str, str) else []

    if score > 2:
        return "CLEAR CONSENSUS"
    elif score == 2: 
        return "REASONABLE INFERENCE"
    elif score == 1:
        return "NEED TO CHECK" # need to check: {model: seller aspect, production line: title, brand: inference} 给我一个dict 或者。。
    else: # double check if there is other value than None
        return "MISSING" 


def generate_self_refine_prompt(data_row, tokenizer, system_prompt_path, user_prompt_path, step_type,
                                aspect_definitions_all, # The full nested dict from transform_to_nested_aspect_rules_dict
                                data_type, 
                                current_json_output=None, # Output from previous generation step
                                feedback_text=None,  # Feedback from critique step
                               ):     
    """
    Generates a prompt for either the feedback or refinement step of Self-Refine.
    """
    title = data_row["title"]
    include_seller_tags = "seller_tags" in data_type
    include_des = "des" in data_type
    include_ums_exps = "ums_exps" in data_type
    include_ums_def = "ums_def" in data_type
    include_images = "images" in data_type
    image_url = data_row.get("Zoomed_GALLERY_URL", "") if include_images else None

    description = data_row.get("description", "") if include_des else None # Use decoded if available
    category = data_row["category_name"]
    # seller_aspects_str = str(data_row["seller_aspects"]) # Ensure it's a string
    seller_aspects_str = str(data_row.get("seller_aspects", "")) if include_seller_tags else ""

    categ_id = data_row["CATEG_ID"]
    tag_mlt_val_yn_str = str(data_row.get("TAG_MLT_VAL_YN", "")) # Get from data_row

    reasoning_steps=data_row['reasoning_steps_text']    

    current_category_definitions = aspect_definitions_all.get(categ_id, {})
    aspects_for_prompt_str = format_aspect_definitions_with_rules_and_examples(current_category_definitions, 
                                                                            tag_mlt_val_yn_str, 
                                                                            include_ums_def=include_ums_def,
                                                                            include_ums_exps=include_ums_exps)

    aspect_rules_only_str = format_aspect_multivalue_rules_only(
                current_category_definitions,
                tag_mlt_val_yn_str)


    
    parsed_json = {}  # Initialize as empty dict by default
    if isinstance(current_json_output, str) and current_json_output:
        try:
            parsed_json = json.loads(current_json_output)
            if not isinstance(parsed_json, dict):
                # If the parsed result is not a dict (e.g., "null" or a list), treat as empty dict
                parsed_json = {}
        except json.JSONDecodeError:
            # If the string is not valid JSON, keep as empty dict and log a warning
            logger.warning(f"Could not parse 'current_json_output' as JSON: {current_json_output[:100]}...")
            parsed_json = {}


    scoring_context_dict = {}
    precalculated_scores_str = ""
    

    action_plan = {
        'CLEAR CONSENSUS': {},
        'REASONABLE INFERENCE': {},
        'NEED TO CHECK': {},
        'MISSING': {},
    }
    evidence_for_check = {}

    # for aspect in ["Brand", "Model", "Product Line", "Department", "Material"]:
    for aspect in CORE_ASPECTS_LIST:
        current_value = parsed_json.get(aspect)
        total_score, available_sources = calculate_total_possible_score(data_row, aspect, current_category_definitions)
        score = data_row.get(f'score_{aspect}', None)
        sources = data_row.get(f'sources_{aspect}', 'N/A')
        scoring_context_dict[aspect] = {
            "total_possible_score": total_score,
            "available_sources": available_sources,
            "precalculated_scores":score,
            "used_sources": sources
        }
        # print(f"aspect is {aspect}, current value is {current_value} score is {score} and sources are {sources}")
        status = determine_attribute_status(current_value, score, total_score, sources)
        # print(f"status is {status}")

        action_plan[status][aspect] = current_value if not is_value_invalid(current_value) else "MISSING"

        if status == "NEED TO CHECK":
            evidence_for_check[aspect] = f"(Supported by: {sources})"


    action_plan_str_parts = []
    for status, aspects_dict in action_plan.items():
        if aspects_dict: # Only show categories that have items
            # Format the dictionary of aspects into a string
            aspects_str = ", ".join([f"'{k}': '{v}'" for k, v in aspects_dict.items()])
            
            # For 'NEED TO CHECK', append the evidence
            if status == "NEED TO CHECK":
                evidence_str_parts = []
                for aspect, value in aspects_dict.items():
                    evidence = evidence_for_check.get(aspect, "")
                    evidence_str_parts.append(f"'{aspect}' {evidence}")
                aspects_str = ", ".join(evidence_str_parts)

            action_plan_str_parts.append(f"- {status}: {{ {aspects_str} }}")
            
    final_action_plan_str = "\n".join(action_plan_str_parts)    
    #Step 2: Format this dictionary into a string for the prompt
    # This keeps the formatting logic close to where the prompt is built.
    total_score_lines = []
    precalculated_score_lines = []
    for aspect, data in scoring_context_dict.items():
        total_score = data["total_possible_score"]
        available_sources = ", ".join(data["available_sources"])
        total_score_lines.append(f"- For '{aspect}', the Total Possible Score is {total_score} based on: {available_sources}.")
        
        precalc_score = data["precalculated_scores"]
        used_sources_str = data["used_sources"]
        precalculated_score_lines.append(f"- {aspect}: Score {precalc_score} (Sources: {used_sources_str if used_sources_str else 'None'})")

    total_score_context_str = "\n".join(total_score_lines)
    precalculated_scores_str = "\n".join(precalculated_score_lines)
    
    system_prompt = load_prompt_from_file(system_prompt_path)
    # User message content will vary based on step_type
    user_message_kwargs = {
        "title": title,
        "description": description,
        "category": category,
        "seller_aspects": seller_aspects_str,
        "aspects_with_definitions_rules": aspects_for_prompt_str, # Formatted string
    }
    if step_type == "feedback":
        user_message_kwargs["current_json_output"] = str(current_json_output) # Ensure string
        # user_message_kwargs["total_score_context"] = total_score_context_str
        # user_message_kwargs["precalculated_scores"] = precalculated_scores_str
        user_message_kwargs["reasoning_steps"] = str(reasoning_steps)
        user_message_kwargs["final_action_plan_str"] = final_action_plan_str 
        user_message_kwargs["aspect_rules_only"] = aspect_rules_only_str 
    elif step_type == "refine":
        user_message_kwargs["initial_json_output"] = str(current_json_output)
        user_message_kwargs["feedback_text"] = str(feedback_text)
    elif step_type == "synthesis":
        user_message_kwargs = {
            "current_json_output": str(current_json_output), # Ensure string
            "detailed_analysis_text": str(feedback_text)
        }
    else:
        raise ValueError(f"Unknown step_type for self-refine: {step_type}")

    # We need a modified get_user_message or direct formatting here
    # For simplicity, let's format directly based on user_prompt_path content
    user_prompt_template = load_prompt_from_file(user_prompt_path)
    if user_prompt_template is None:
        raise FileNotFoundError(f"User prompt template not found at {user_prompt_path}")
    
    try:
        user_message = user_prompt_template.format(**user_message_kwargs)
    except KeyError as e:
        logger.error(f"Missing key for user_prompt_template {user_prompt_path}: {e}")
        logger.error(f"Available keys in user_message_kwargs: {user_message_kwargs.keys()}")
        raise

    if include_images and image_url and image_url.strip():
        # If we have an image, use the multimodal packer
        logger.info(f"Generating multimodal self-refine prompt for step '{step_type}'.")
        return get_multimodal_prompt_for_llm(
            system_prompt, user_message, image_url
        )
    else:
        # Otherwise, use the standard text-only packer
        return get_prompt_for_llm(system_prompt, user_message, tokenizer)
        

def extract_reasoning_steps(raw_output_text: str) -> str:
    """
    Extracts the step-by-step reasoning part from the raw LLM output.
    It looks for patterns like "Step 1:", "1.", "Step 2:", "2.", etc.,
    up to the point where "Identified Item:" begins.

    Args:
        raw_output_text (str): The full text generated by the LLM in the initial step.

    Returns:
        str: A string containing only the extracted reasoning steps, or an empty string if not found.
    """
    if not isinstance(raw_output_text, str):
        return ""

    # Use regex to locate the reasoning segment
    # Start: look for "Step 1", "1.", "**Step 1**", etc. (case-insensitive)
    # End: just before "Identified Item:"
    match = re.search(r"(?is)(?:step\s*1|1\.).*?(?=Identified Item:)", raw_output_text)

    if match:
        return match.group(0).strip()
    else:
        # Fallback: if pattern is not found, split by "Identified Item:"
        parts = raw_output_text.split("Identified Item:")
        if len(parts) > 1:
            return parts[0].strip()

    return ""

def extract_final_json_candidate(raw_output_text: str) -> str:
    """
    Extracts only the final "Identified Item" and "Generated Aspects and Values" part.
    """
    if not isinstance(raw_output_text, str):
        return ""
    
    match = re.search(r"(?is)Identified Item:.*", raw_output_text)
    if match:
        return match.group(0).strip()
    return ""



def parse_and_restructure_source_json(json_string: str) -> str:
    """
    Parses a JSON-like string from the LLM, which may contain duplicate keys
    and values with embedded sources, and restructures it into a nested JSON format.

    Args:
        json_string (str): A string from the LLM, e.g.,
                           '{"Brand": "Unbranded (Source: Seller Aspects)", "Character": "Mickey Mouse (Source: Inference)", "Character": "Donald Duck (Source: Title, Description)"}'

    Returns:
        str: A properly formatted JSON string in the target structure, or an empty JSON object '{}' on failure.
             e.g., '{"Brand": [{"value": "Unbranded", "source": ["Seller Aspects"]}], "Character": [{"value": "Mickey Mouse", "source": ["Inference"]}, {"value": "Donald Duck", "source": ["Title", "Description"]}]}'
    """
    if not isinstance(json_string, str) or not json_string.strip():
        return "{}"

    # Step 1: Handle potential duplicate keys using a regex-based approach.
    # This is more robust than json.loads() which doesn't support duplicate keys.
    # The regex finds all "key": "value (Source: ...)" pairs.
    pattern = re.compile(r'"([^"]+)"\s*:\s*"([^"]+)"')
    matches = pattern.findall(json_string)

    if not matches:
        # Fallback for simple JSON without duplicates, but this is less safe.
        try:
            data = json.loads(json_string)
            if isinstance(data, dict):
                # Convert the simple dict to a list of tuples to match the regex output format
                matches = list(data.items())
            else:
                return "{}"
        except json.JSONDecodeError:
            logger.warning(f"Could not parse source JSON: {json_string[:100]}")
            return "{}"

    # Step 2: Use defaultdict to easily append values for the same key.
    structured_data = defaultdict(list)
    source_pattern = re.compile(r'\s*\((?:Source|source):\s*([^)]+)\)')

    for key, full_value in matches:
        value_part = full_value
        source_part = ""

        # Find and separate the source from the value
        source_match = source_pattern.search(full_value)
        if source_match:
            value_part = source_pattern.sub('', full_value).strip()
            source_part = source_match.group(1).strip()
        
        # Clean up the source list
        sources = [s.strip() for s in source_part.split(',') if s.strip()]

        # Build the object for this value
        value_object = {
            "value": value_part,
            "source": sources
        }
        
        # Append it to the list for that key
        structured_data[key].append(value_object)

    # Step 3: Convert defaultdict to a regular dict and then to a JSON string.
    try:
        final_json_string = json.dumps(dict(structured_data), indent=2)
        return final_json_string
    except TypeError:
        logger.error(f"Failed to serialize structured data for: {json_string[:100]}")
        return "{}"



def convert_simple_json_to_list_format(json_string: str) -> str:
    """
    Converts a JSON string with simple key:value pairs to a format where
    each value is a list of strings. It handles single values, comma-separated
    multi-values, and potential JSON errors gracefully.

    Args:
        json_string: e.g., '{"Brand": "Nike", "Material": "Cotton, Polyester"}'

    Returns:
        A new JSON string: e.g., '{"Brand": ["Nike"], "Material": ["Cotton", "Polyester"]}'
        Returns an empty JSON object '{}' if the input is invalid.
    """
    if not isinstance(json_string, str) or not json_string.strip():
        return "{}"

    try:
        data = json.loads(json_string)
    except json.JSONDecodeError:
        logger.warning(f"Could not parse JSON for list conversion: {json_string[:100]}")
        return "{}"

    if not isinstance(data, dict):
        return "{}"

    new_data = {}
    for key, value in data.items():
        if isinstance(value, str):
            # Split comma-separated values and strip whitespace from each part
            # This correctly handles "Cotton, Polyester" -> ["Cotton", "Polyester"]
            # and "Nike" -> ["Nike"]
            new_data[key] = [item.strip() for item in value.split(',') if item.strip()]
        elif isinstance(value, list):
            # If it's already a list, just ensure all items are strings
            new_data[key] = [str(item).strip() for item in value if str(item).strip()]
        else:
            # For other data types (int, bool), convert to string and wrap in a list
            str_value = str(value).strip()
            if str_value:
                new_data[key] = [str_value]

    return json.dumps(new_data)
