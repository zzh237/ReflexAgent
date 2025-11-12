import os

from vllm import LLM
import json
import logging
from typing import List

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_llm(
    model_cache_path,
    tensor_parallel_size,
    max_model_len,
    enable_prefix_caching,
    trust_remote_code,
    disable_log_stats=True,
    **kwargs,
):
    os.environ["TRANSFORMERS_CACHE"] = (
        f"/data/{kwargs['namespace']}/notebooks/rishajain/model_cache"
    )
    os.environ["HF_HOME"] = (
        f"/data/{kwargs['namespace']}/notebooks/spradeepkumarsreeka/model_cache"
    )

    is_multimodal = "VL" in model_cache_path

    vllm_params = {
            "model": model_cache_path,
            "tensor_parallel_size": tensor_parallel_size,
            "max_model_len": max_model_len,
            "enable_prefix_caching": enable_prefix_caching,
            "disable_log_stats": disable_log_stats,
            "trust_remote_code": trust_remote_code,
            # Default parameters from your colleague's code
        }

    if is_multimodal:
        print("use multimodal")
        vllm_params["gpu_memory_utilization"] = 0.95
        vllm_params["kv_cache_dtype"] = "auto"
        vllm_params["dtype"] = "auto"
        vllm_params["limit_mm_per_prompt"] = {"image": 1}
    else:
        vllm_params["guided_decoding_backend"] = "outlines"

    llm = LLM(**vllm_params)

    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def generate_llm_output(data_df, sampling_params, llm, tokenizer, **kwargs):
    """
    The function generates responses for prompts using a language model and organizes the responses into
    chunks before adding them to a DataFrame.

    :param data_df: The `data_df` parameter is a DataFrame containing prompts that you want to generate
    responses for. It seems like the prompts are stored in a column named "prompts" in the DataFrame.
    The function flattens the list of prompts, generates responses for each prompt using the provided
    language model (`llm
    :param sampling_params: The `sampling_params` parameter in the `generate_llm_output` function is
    used to specify the sampling parameters for generating responses using the language model (`llm`).
    These parameters can include settings such as temperature, max_tokens, top_p, and other parameters
    that control how the language model generates text based
    :param llm: The `llm` parameter in the `generate_llm_output` function is likely referring to a
    language model that is used to generate responses based on given prompts. This language model is
    used to generate responses for each prompt in the input data
    :param tokenizer: The `tokenizer` parameter in the `generate_llm_output` function is used to
    tokenize the input prompts before passing them to the language model for generating responses.
    Tokenization involves breaking down the text into smaller units such as words or subwords, which
    helps the model understand and process the input text more
    :return: The function `generate_llm_output` returns the input `data_df` DataFrame with an additional
    column "responses" that contains the generated responses for each prompt.
    """

    prompts = data_df[kwargs["prompt_column_name"]].tolist()
    # Check if we need JSON validation
    is_json_output = kwargs.get("verify_json", False)
    max_retries = 5 if is_json_output else 0
    
    data_type = kwargs.get("data_type", "")
    is_multimodal = "images" in data_type
    # --- 2. THE CRITICAL CHANGE: PREPARE THE MULTIMODAL DATA ---
    tmp_response = []
    if is_multimodal:
        print("Multimodal mode detected. Preparing image data...")
        # We need to build a parallel list of MultiModalData objects
        try:
            # NOTE: vLLM's .chat() method might not support batching in all versions.
            # If batching fails, we will need to loop. Let's assume it works for now.
            outputs = llm.chat(messages=prompts, sampling_params=sampling_params)
            for output in outputs:
                tmp_response.append(output.outputs[0].text)
        except Exception as e:
            logger.error(f"Error during batched llm.chat(): {e}. Processing one by one.")
            tmp_response = []
            for msg_list in tqdm(prompts, desc="Processing Multimodal Prompts"):
                try:
                    # Use the .chat() method which correctly handles this format
                    outputs = llm.chat(messages=msg_list, sampling_params=sampling_params)
                    tmp_response.append(outputs[0].outputs[0].text)
                except Exception as e:
                    logger.error(f"Error during llm.chat(): {e}. Appending empty string.")
                    tmp_response.append("")
    
    else:
        # For text-only, we call it normally
        response = llm.generate(prompts, sampling_params)
        # Convert response into a list
        for i in response:
            tmp_response.append(i.outputs[0].text)
    
    # If JSON verification is required, validate and retry failed outputs
    if is_json_output:
        logger.info("JSON verification enabled. Verifying outputs...")
        # Keep the original responses, we'll only update the failed ones
        final_responses = tmp_response.copy()  # Make a copy to preserve original responses
        failed_indices = []
        
        # First validation pass - identify invalid JSON responses
        for idx, response_text in enumerate(tmp_response):
            try:
                # Try to parse the response as JSON
                json.loads(response_text)
                # Valid JSON - no need to do anything, already in final_responses
            except json.JSONDecodeError:
                logger.warning(f"Invalid JSON at index {idx}. Will retry.")
                failed_indices.append(idx)
        
        # Retry loop for failed outputs
        if failed_indices:
            retry_count = 0
            remaining_indices = failed_indices.copy()  # Keep track of still-failing indices
            
            while remaining_indices and retry_count < max_retries:
                retry_count += 1
                logger.info(f"Retry attempt {retry_count} for {len(remaining_indices)} failed JSON outputs.")
                
                # Prepare prompts for retry with added instruction to ensure JSON output
                retry_prompts = []
                for idx in remaining_indices:
                    original_prompt = prompts[idx]
                    # Add instruction to ensure JSON output
                    if "MAKE SURE THAT THE OUTPUT IS JSON ONLY" not in original_prompt:
                        enhanced_prompt = f"{original_prompt}\n\nMAKE SURE THAT THE OUTPUT IS JSON ONLY."
                        retry_prompts.append(enhanced_prompt)
                    else:
                        retry_prompts.append(original_prompt)
                
                logger.info("Added JSON instruction to retry prompts")
                # Generate new responses for failed indices
                retry_responses = llm.generate(retry_prompts, sampling_params)
                
                # Process retry results
                still_failing = []  # Track indices that are still failing
                for i, idx in enumerate(remaining_indices):
                    retry_text = retry_responses[i].outputs[0].text
                    try:
                        # Validate JSON
                        json.loads(retry_text)
                        final_responses[idx] = retry_text  # Update the response at the original index
                        logger.info(f"Successfully fixed JSON at index {idx} on retry {retry_count}")
                    except json.JSONDecodeError:
                        logger.warning(f"Still invalid JSON at index {idx} after retry {retry_count}")
                        still_failing.append(idx)
                        if retry_count == max_retries:
                            # Last attempt, keep the latest result even if invalid
                            final_responses[idx] = retry_text
                
                # Update remaining_indices for the next iteration
                remaining_indices = still_failing
            
            if remaining_indices:
                logger.warning(f"Could not fix JSON for {len(remaining_indices)} outputs after {max_retries} retries")
            
            # Ensure we use the updated responses
            tmp_response = final_responses

    data_df[kwargs["output_column_name"]] = tmp_response

    return data_df
