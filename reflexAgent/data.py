import os
import pandas as pd

# CORE_ASPECTS_LIST = [
#     "Department",
#     "Brand",
#     "Model",
#     "Product Line",
#     "Material",
#     "Color",
#     "Features",
#     "Performance/Activity",
#     "Shoe Shaft Style",
#     "Style Code",
#     "Type",
#     "US Shoe Size",
#     "Upper Material",
#     "Year Manufactured",
# ]

CORE_ASPECTS_LIST = [
    "Skirt Length",
    "Color",
]


# Define the mapping of Core Aspects to their possible synonym keys found in
# seller-provided data. All keys here should be lowercase for case-insensitive matching.
# CORE_ASPECT_SYNONYM_MAP = {
#     "Department": [
#         "department"
#     ],
#     "Brand": [
#         "brand"
#     ],
#     "Model": [
#         "model"
#     ],
#     "Product Line": [
#         "product line"
#     ],
#     "Material": [
#         "material", 
#         "fabric", 
#         "fabric content", 
#         "lining material", 
#         "shell material", 
#         "exterior material", 
#         "handle/strap material",
#         "insulation material"
#     ],
#     "Color": [
#         "color", 
#         "exterior color"
#     ],
#     "Features": [
#         "features"
#     ],
#     "Performance/Activity": [
#         "performance/activity", 
#         "activity"
#     ],
#     "Shoe Shaft Style": [
#         "shoe shaft style"
#     ],
#     "Style Code": [
#         "style code",
#         "style number",
#         "mpn",
#         "manufacturer part number"
#     ],
#     "Type": [
#         "type",
#         "style"
#     ],
#     "US Shoe Size": [
#         "us shoe size",
#         "shoe size",
#         "size"
#     ],
#     "Upper Material": [
#         "upper material"
#     ],
#     "Year Manufactured": [
#         "year manufactured",
#         "model year"
#     ],
# }

CORE_ASPECT_SYNONYM_MAP = {
    "Skirt Length": ["skirt length", "dress length"],
    "Color": ["color", "exterior color"],
}


# global_ums_definitions_and_examples = {
#         "Department": {
#             "definition": "Gender and/or age grouping characterized by the category.",
#             "examples": ['Unisex Adults', 'Teens', 'Women', 'Men', 'Unisex Baby & Toddler', 'Unisex Kids']
#         },
#         # You could add defaults for other core aspects here as well if needed.
#         "Brand": {"definition": "Name of the brand, designer, or artist that produces the product. This may be the same or different from the manufacturer.", 
#                 "examples": []},
#         "Model": {"definition": "Brand or manufacturer's specific name used for the product, characterized by brand followed by model name", 
#                 "examples": []},
#         "Product Line": {"definition": "Manufacturer collection or collaboration that the product belongs to", 
#                 "examples": []},
#         "Material": {"definition": "Main or most used material of the product itself, does not include the product’s packaging", 
#                 "examples": []},
        
#         "Color": {
#         "definition": "Main color of the product itself. If the product has multiple colors, enter the main or most dominant color in the open field first and then add the additional colors, separating the colors by a comma. If the product has multiple colors with no dominant colors, select “Multicolor”. This doesn't include the product's packaging.",
#         "examples": []
#         },
#         "Features": {
#             "definition": "Secondary attributes or functions that are not essential to the main function of the product.",
#             "examples": []
#         },
#         "Performance/Activity": {
#             "definition": "Type of activity the product is best suited for.",
#             "examples": []
#         },
#         "Shoe Shaft Style": {
#             "definition": "Distinct design appearance of the product characterized by height.",
#             "examples": []
#         },
#         "Style Code": {
#             "definition": "Manufacturers use style codes to identify products. Style Code is one of the inputs that helps eBay determine item eligibility for Authenticity Guarantee. It is typically a combination of numbers, letters, and/or symbols, and can be the same as the model number or part number.",
#             "examples": []
#         },
#         "Type": {
#             "definition": "Specific type of product that is being sold in the product listing.",
#             "examples": []
#         },
#         "US Shoe Size": {
#             "definition": "Size of the shoes, using US standard sizes.",
#             "examples": []
#         },
#         "Upper Material": {
#             "definition": "Main material of the product's upper component.",
#             "examples": []
#         },
#         "Year Manufactured": {
#             "definition": "Year the product was produced by the manufacturer, not the same as the year the product was sold or the product’s expiration date.",
#             "examples": []
#         }
# }


global_ums_definitions_and_examples = {
    "Skirt Length": {
        "definition": "The length of the skirt, measured from the waist to the hem.",
        "examples": ["Mini", "Knee-Length", "Midi", "Maxi"]
    },
    "Color": {
        "definition": "Main color of the product itself. If the product has multiple colors, enter the main or most dominant color. If no dominant color, select 'Multicolor'.",
        "examples": ["Blue","White","Red"]
    },
}
 
    

def create_zoomed_image_url(gallery_url):
    """
    Transforms a standard eBay gallery URL into a high-resolution (1600px) URL.
    Returns an empty string if the input is invalid.
    """
    if not isinstance(gallery_url, str) or not gallery_url.strip():
        return ''
    try:
        # Example URL: https://i.ebayimg.com/images/g/AbcDEfgHIJKLMnOp/s-l225.jpg
        # We need to replace the size part (s-l225.jpg) with s-l1600.jpg
        # The key part is the image ID: AbcDEfgHIJKLMnOp
        parts = gallery_url.split('/')
        if len(parts) >= 2 and parts[-2]:
             # The image ID is the second to last part
            image_id = parts[-2]
            return f"https://i.ebayimg.com/images/g/{image_id}/s-l1600.jpg"
        else:
            return '' # Return empty if format is unexpected
    except Exception:
        return '' # Gracefully handle any errors


def read_json_file(file_path):
    """
    The function `read_json_file` reads a JSON file using pandas and handles any value error that may
    occur.

    :param file_path: The `file_path` parameter in the `read_json_file` function is a string that
    represents the path to the JSON file that you want to read and load into a pandas DataFrame. Make
    sure to provide the full path to the JSON file including the file name and extension (e.g., "C
    :return: The function `read_json_file` will return the data read from the JSON file if successful,
    or `None` if there is an error reading the file.
    """
    try:
        data = pd.read_json(file_path)
        return data
    except ValueError as e:
        print(f"Error reading JSON file: {e}")
        return None


def read_csv_file(file_path):
    """
    The function `read_csv_file` reads a CSV file and returns its data, handling any value errors that
    may occur.

    :param file_path: The `file_path` parameter in the `read_csv_file` function is a string that
    represents the file path to the CSV file that you want to read and load into a pandas DataFrame.
    Make sure to provide the full path to the CSV file including the file name and extension (e.g., "
    :return: The function `read_csv_file` is returning the data read from the CSV file if successful, or
    `None` if there is a `ValueError` while reading the file.
    """
    try:
        data = pd.read_csv(file_path)
        return data
    except ValueError as e:
        print(f"Error reading CSV file: {e}")
        return None


def get_data(RAW_DATA_FILE_PATH, ASPECTS_FILE_PATH):
    """
    The function `get_data` reads a JSON file and a CSV file and returns the data and aspects extracted
    from them.

    :param RAW_DATA_FILE_PATH: The `RAW_DATA_FILE_PATH` parameter is the file path to a JSON file
    containing raw data that you want to read and process in your code. This function `read_json_file`
    reads the JSON file and returns the data
    :param ASPECTS_FILE_PATH: The `ASPECTS_FILE_PATH` parameter is the file path to a CSV file that
    contains aspects related to the raw data. This file will be read in the `get_data` function to
    extract the aspects information
    :return: The function `get_data` returns two variables: `data` and `aspects`. The `data` variable
    contains the contents of a JSON file read from the `RAW_DATA_FILE_PATH`, and the `aspects` variable
    contains the contents of a CSV file read from the `ASPECTS_FILE_PATH`.
    """
    data = read_json_file(RAW_DATA_FILE_PATH)
    aspects = read_csv_file(ASPECTS_FILE_PATH)
    return data, aspects


def convert_item_specifics_to_extractions_list(item_specifics_string):
    """
    Converts a string in the format "TAG_NAME1 ::: VALUE1 ;;; TAG_NAME2 ::: VALUE2 ..."
    into a list of dictionaries like [{"aspect_name": "TAG_NAME1", "aspect_value": "VALUE1"}, ...].
    """
    # Return an empty list if the input is NaN, not a string, or an empty string
    if pd.isna(item_specifics_string) or not isinstance(item_specifics_string, str) or item_specifics_string.strip() == "":
        return []

    extractions = []
    pairs = item_specifics_string.split(' ;;; ')
    for pair_str in pairs:
        if ' ::: ' in pair_str:
            try:
                # Split only once in case the value contains ':::'
                name, value = pair_str.split(' ::: ', 1)
                name = name.strip()
                value = value.strip()
                # Ensure both name and value are not empty
                if name and value:
                    extractions.append({"aspect_name": name, "aspect_value": value})
            except ValueError:
                # If splitting fails (e.g., the format isn't exactly name ::: value), skip it or optionally log it
                # print(f"Warning: Could not parse pair: '{pair_str}' in '{item_specifics_string}'")
                continue 
    return extractions




def parse_all_item_specifics_to_dict(item_specifics_string):
    """
    Converts a string in the format:
    "TAG_NAME1 ::: VALUE1 ;;; TAG_NAME2 ::: VALUE2 ..."
    into a dictionary where the keys are the parsed TAG_NAMEs
    and the values are the corresponding TAG_VALUE_TXTs.
    """
    aspect_dict = {}  # Initialize an empty dictionary to store parsed attributes

    if pd.isna(item_specifics_string) or not isinstance(item_specifics_string, str) or item_specifics_string.strip() == "":
        return aspect_dict  # Return an empty dictionary if input is invalid or empty

    pairs = item_specifics_string.split(' ;;; ')
    for pair_str in pairs:
        if ' ::: ' in pair_str:
            try:
                name, value = pair_str.split(' ::: ', 1)  # Split only once at most
                name = name.strip()
                value = value.strip()
                if name:  
                    # If the same attribute name appears multiple times,
                    # the later one will overwrite the previous one.
                    # If you want to collect values into a list instead,
                    # the logic here should be modified accordingly.
                    aspect_dict[name] = value
            except ValueError:
                continue 
    return aspect_dict


INVALID_VALUES_SET = {
    "does not apply", 
    "n/a", 
    "not applicable", 
    "na",
    "none",
    # Add more values here if needed
}

def is_value_invalid(value):
    """
    Checks if a given value is considered invalid (NaN, empty, or a placeholder).
    Performs a case-insensitive check for string values.
    """
    if pd.isna(value):
        return True
    if isinstance(value, str):
        if value.strip() == "" or value.strip().lower() in INVALID_VALUES_SET:
            return True
    return False

def clean_seller_aspects(seller_aspects_dict: dict) -> dict:
    """
    Cleans the seller_aspects dictionary to keep only relevant and valid information
    for the five core attributes.

    Args:
        seller_aspects_dict (dict): The raw dictionary of seller-provided aspects.

    Returns:
        dict: A cleaned dictionary containing only relevant aspects.
    """
    if not isinstance(seller_aspects_dict, dict):
        return {}

    cleaned_aspects = {}

    relevant_keys_map = CORE_ASPECT_SYNONYM_MAP
    all_relevant_lowercase_keys = set()
    for keys_list in relevant_keys_map.values():
        all_relevant_lowercase_keys.update(keys_list)

    for key, value in seller_aspects_dict.items():
        if is_value_invalid(value):
            continue

        key_lower = key.lower()
        if 'model' in relevant_keys_map and key_lower not in relevant_keys_map['model']:
            pass

    for key, value in seller_aspects_dict.items():
        if not is_value_invalid(value):
            cleaned_aspects[key] = value

    return cleaned_aspects


def clean_and_filter_seller_aspects(seller_aspects_dict: dict) -> dict:
    """
    Cleans and filters the seller_aspects dictionary.
    1. Removes key-value pairs with invalid values (e.g., 'N/A').
    2. Keeps ONLY key-value pairs where the key is relevant to one of the five core attributes.
    """
    if not isinstance(seller_aspects_dict, dict):
        return {}

    CORE_ASPECT_RELEVANT_KEYS = CORE_ASPECT_SYNONYM_MAP

    key_to_core_aspect_map = {}
    for core_aspect, key_list in CORE_ASPECT_RELEVANT_KEYS.items():
        for key in key_list:
            key_to_core_aspect_map[key] = core_aspect

    filtered_aspects = {}
    for original_key, value in seller_aspects_dict.items():
        if is_value_invalid(value):
            continue

        key_lower = original_key.lower()
        if key_lower in key_to_core_aspect_map:
            filtered_aspects[original_key] = value

    return filtered_aspects


def get_data_fashion(RAW_DATA_FILE_PATH, ASPECTS_FILE_PATH):
    """
    Reads CSV, creates the high-resolution image URL, and prepares the data.
    """
    # Assuming your raw CSV file has a 'GALLERY_URL' column
    df = pd.read_csv(RAW_DATA_FILE_PATH)

    # Create the zoomed image URL column
    if 'GALLERY_URL' in df.columns:
        df['Zoomed_GALLERY_URL'] = df['GALLERY_URL'].apply(create_zoomed_image_url)
    else:
        print("Warning: 'GALLERY_URL' column not found. Image processing will be disabled.")
        df['Zoomed_GALLERY_URL'] = ''

    data_df = df.copy()
    data_df.rename(columns={
        'AUCT_TITL': 'title',
        'ITEM_DESCRIPTION_DECODED': 'description',
        'LEAF_CATEG_NAME': 'category_name'
    }, inplace=True)

    keep_cols = [
        'ITEM_ID', 'title', 'description', 'seller_aspects',
        'category_name', 'CATEG_ID', 'Zoomed_GALLERY_URL'
    ]
    existing_keep_cols = [col for col in keep_cols if col in data_df.columns]
    data_df_keep = data_df[existing_keep_cols].copy()

    aspects_df = pd.read_csv(ASPECTS_FILE_PATH)

    return data_df_keep, aspects_df


def create_temp_csv_for_eva(temp_sub_dir, file_name, df):
    file_path = os.path.join(temp_sub_dir, file_name)
    df.to_csv(file_path)

def create_temp_dir_for_eva(timestamp, namespace, model_name, data_type):
    temp_base_dir = f"/data/{namespace}/notebooks/zzhang12/VeritasLLM/veritasllm/temp"
    temp_sub_dir = os.path.join(temp_base_dir, data_type, f"{timestamp}_{model_name}")
    os.makedirs(temp_sub_dir, exist_ok=True)
    return temp_sub_dir


def create_self_refine_temp_dir(base_path, timestamp, CATEG_NAME, MODEL_NAME, data_type):
    temp_base_dir = os.path.join(base_path, "temp", CATEG_NAME, "self_refine", data_type)
    # Sanitize model_name for directory
    
    run_specific_dir = os.path.join(temp_base_dir, f"{timestamp}_{MODEL_NAME}")
    os.makedirs(run_specific_dir, exist_ok=True)
    return run_specific_dir