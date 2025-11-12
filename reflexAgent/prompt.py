def load_prompt_from_file(file_path):
    """
    The function `load_prompt_from_file` reads and returns the text content of a file specified by the
    `file_path`, handling file not found and other exceptions.

    :param file_path: The `file_path` parameter in the `load_prompt_from_file` function is a string that
    represents the path to the file from which you want to load the prompt text. It should include the
    file name and its location in the file system. For example, it could be something like "C:/
    :return: The function `load_prompt_from_file` returns the text content of the file located at the
    specified `file_path`. If the file is not found, it prints an error message and returns `None`. If
    any other exception occurs during the file loading process, it also prints an error message and
    returns `None`.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            prompt_text = file.read()
        return prompt_text
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None
    except Exception as e:
        print(f"Error loading prompt file: {e}")
        return None


def get_user_message(
    title,
    description,
    category,
    seller_aspects,
    variation_traits,
    raw_output_text,
    raw_source_text,
    user_prompt_file_path,
    step,
    inferred_output=None,
    aspect_rules_only=None, 
    aspects_with_definitions=None,
):
    """
    The function `get_user_message` loads a prompt template from a file and fills in placeholders with
    provided values to generate a user message.

    :param title: The `title` parameter is typically a string that represents the title of a product or
    listing. It is used to provide a concise and descriptive name for the item being sold or displayed
    :param description: The `get_user_message` function takes in several parameters to generate a user
    message based on a prompt template loaded from a file. Here's a brief description of each parameter:
    :param category: The `get_user_message` function takes in several parameters to generate a user
    message using a prompt template loaded from a file. The parameters are:
    :param seller_aspects: Seller aspects refer to specific attributes or characteristics of the seller
    that may be relevant to the product or service being offered. These aspects could include the
    seller's reputation, experience, location, or any other information that potential buyers may find
    important when making a purchasing decision
    :param variation_traits: Variation traits typically refer to specific attributes or characteristics
    of a product that can vary across different versions or options of that product. For example, if you
    are selling t-shirts, variation traits could include size, color, material, and design options.
    These traits help customers choose the specific version of the product
    :param user_prompt_file_path: The `get_user_message` function takes in several parameters to
    generate a user message using a prompt template loaded from a file specified by
    `user_prompt_file_path`. The parameters are as follows:
    :return: The function `get_user_message` returns a formatted user prompt message using the provided
    arguments `title`, `description`, `category`, `seller_aspects`, and `variation_traits` by loading a
    prompt template from a file specified by `user_prompt_file_path` and formatting it with the provided
    values.
    """
    prompt_template = load_prompt_from_file(user_prompt_file_path)
    if step == 0:
        return prompt_template.format(
            title=title,
            description=description,
            category=category,
            seller_aspects=seller_aspects,
            variation_traits=variation_traits,
        )
    elif step == 1:
        return prompt_template.format(raw_output_text=raw_output_text)
    elif step == 2:
        return prompt_template.format(
            title=title,
            description=description,
            category=category,
            seller_aspects=seller_aspects,
            variation_traits=variation_traits,
            raw_output_text=raw_output_text,
            raw_source_text=raw_source_text,
            aspects_with_definitions=aspects_with_definitions,
            aspect_rules_only=aspect_rules_only
        )
    elif step == 3:
        return prompt_template.format(raw_output_text=raw_output_text)


def get_prompt_for_llm(system_prompt, user_message, tokenizer):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return prompt

def get_multimodal_prompt_for_llm(system_prompt, user_message, image_url):
    """
    Builds a multimodal prompt in the special list-of-dicts format.
    The user's content is now a LIST containing text and an image URL.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_message},
                {"type": "image_url", "image_url": {"url": image_url}}
            ]
        }
    ]
    return messages
