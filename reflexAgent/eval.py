import pandas as pd 
from utils import logger
import json
import logging
logger = logging.getLogger(__name__)
from data import CORE_ASPECTS_LIST

def pre_calculate_scores_from_source_json(data_df: pd.DataFrame, source_json_col: str) -> pd.DataFrame:
    """
    Parses the JSON with source info and calculates a score for each attribute.
    Returns a new DataFrame with scoring information.
    """
    logger.info("Pre-calculating scores from source-annotated JSON...")
    all_scores_data = []

    for _, row in data_df.iterrows():
        item_scores = {'ITEM_ID': row['ITEM_ID']}
        try:
            source_data = json.loads(row[source_json_col])
        except (json.JSONDecodeError, TypeError):
            source_data = {}

        # for aspect in ["Brand", "Model", "Product Line", "Department", "Material"]:
        for aspect in CORE_ASPECTS_LIST:
            value_with_source = source_data.get(aspect, "")
            
            score = 0
            sources = []
            if isinstance(value_with_source, str) and "(Source:" in value_with_source:
                # Simple parsing, can be made more robust with regex
                if "Title" in value_with_source: score += 1; sources.append("Title")
                if "Description" in value_with_source: score += 1; sources.append("Description")
                if "Seller Aspects" in value_with_source: score += 1; sources.append("Seller Aspects")
                if "Inference" in value_with_source: score += 1; sources.append("Inference")
                if "Category" in value_with_source: score += 1; sources.append("Category")
                if "Image" in value_with_source: score += 1; sources.append("Image")
            
            item_scores[f'score_{aspect}'] = score
            item_scores[f'sources_{aspect}'] = ", ".join(sources)
        
        all_scores_data.append(item_scores)
    
    scores_df = pd.DataFrame(all_scores_data)
    if 'ITEM_ID' not in scores_df.columns and not scores_df.empty:
        # This case shouldn't happen with the current logic, but as a safeguard:
        scores_df.reset_index(inplace=True)
        scores_df.rename(columns={'index': 'ITEM_ID'}, inplace=True)
    return scores_df

    