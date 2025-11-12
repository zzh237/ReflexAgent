# Reflex Agentic Workflow

An advanced, multi-phase framework for generating high-quality, trustworthy "golden" product attributes using Large Language Models (LLMs) with an iterative, self-correcting feedback loop. This project builds upon foundational agentic systems by introducing a strategic reasoning layer to enhance accuracy and scalability.

![Reflex Workflow Overview](docs/reflex_flow_1.png)
![Reflex Workflow Loop](docs/reflex_flow_2.png)

## Overview

The Reflex Agentic Workflow addresses the critical challenge of generating accurate product data at scale. Standard single-pass LLM extractions are fast but often unreliable, while manual curation is slow and expensive. Our framework resolves this trade-off by combining a fast, scalable initial extraction with an intelligent, focused refinement loop.

This system is designed to be highly configurable, supporting both text-only and multimodal (text + image) inputs, and is capable of processing a large, customizable set of attributes for any e-commerce category.

## Core Features

-   **Strategic Self-Refinement**: Moves beyond simple feedback by using a deterministic **Scorer** and a rule-based **Action Planner** to intelligently focus refinement efforts only on low-confidence or conflicting attributes.
-   **History-Aware Reasoning**: A **Storer** module maintains a memory of previous attempts for each attribute, enabling the agent to make more informed decisions and detect convergence.
-   **Multimodal Capability**: Can leverage product **images** as a primary source of evidence for visual attributes (e.g., Color, Style), resolving ambiguities that are impossible to solve with text alone.
-   **Data Reliability Filtering**: An initial step identifies and filters out unreliable data sources (e.g., incorrect category) to prevent the agent from being misguided.
-   **End-to-End Automation**: The entire process, from initial generation to iterative refinement and final output, is fully automated.

## Installation

### Prerequisites

-   Python 3.9+
-   PyTorch & CUDA
-   vLLM
-   `pip` package manager

### Setup

1.  **Clone the repository:**
    ```bash
    git clone [your-repo-url]
    cd VeritasLLM # or your project's root directory
    ```

2.  **Set up a virtual environment (recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt # Make sure to create a requirements.txt!
    pip install openpyxl # Required for saving Excel summaries
    ```

## Usage

The framework is executed via the `run2.sh` script, which orchestrates the multi-step generation and refinement process.

### Basic Usage

The script is highly configurable through flags set at the top of the file.

```bash
# Navigate to the scripts directory
cd scripts/

# Execute the main run script
./run2.sh
```

### Configuration in `run2.sh`

The `run2.sh` script is the main entry point. Key variables to configure at the top of the script include:

-   `CATEGORY_NAME`: The product category to process (e.g., "SNEAKER","FASHION").
-   `MODEL_NAME` & `MODEL_CACHE_PATH`: Specify the foundation model to use.
-   `INCLUDE_IMAGES`: Set to `true` to enable multimodal processing.
-   `INCLUDE_DES`, `INCLUDE_SELLER_TAGS`, etc.: Control which data sources are included in the prompts.
-   `MAX_REFINE_ATTEMPTS`: The maximum number of refinement loops per attribute (default is 1, can be increased).
-   `DEBUG_FLAG`: Uncomment to run on a small sample of data for quick testing.

### The Workflow Explained

The process is divided into two main parts:

1.  **Initial Generation (`run_initial_generation_step`)**: A multi-step CoT pipeline (Identify -> Parse -> Generate GS -> Parse GS) creates a "first draft" of attributes for all items in the batch.
2.  **Refinement Loop (`self_refine_main`)**: The core of the framework. For each item, the Scorer, Planner, and Storer work together to iteratively correct the "first draft" until a high-quality, trustworthy output is achieved.


## Sample Dataset for Quick Testing

To facilitate quick iteration and validation, we provide a pre-sampled subset of 200 items derived from the full FASHION dataset. This subset can be used to test the entire Reflex pipeline on a smaller, more manageable scale.

- **Location:**  
  `/data/ebay-slc-h200/notebooks/zzhang12/VeritasLLM/veritasllm/data/SAMP_ITEM_FASHION_CATG_TAG_DESC_SPEC_3_decoded_lt5000_sample200.csv`
  `/data/ebay-slc-h200/notebooks/zzhang12/VeritasLLM/veritasllm/data/FASHION3.csv`

- **Recommended Usage:**  
  To run on this smaller set, update your `run2.sh` script to point to this file as the main input, and optionally enable `DEBUG_FLAG=true` to limit other components for faster iteration.


## Experimental Results

Our evaluation on a manually labeled set of 117 sneaker items demonstrates the effectiveness of the Reflex workflow compared to the baseline single-pass "Agentic" approach.

#### Model Selection

We first compared several backbone LLMs. While Qwen2.5-72B had the highest raw agreement score, qualitative analysis revealed a tendency for "Context-Ignoring Hallucination." We therefore selected Llama 3.3 for its superior reliability and reasoning.

![Model Comparison](docs/model_comparison_score.png)

#### Precision & Recall Gains

The Reflex agent significantly improves performance, especially on challenging attributes. The refinement loop effectively corrects errors and omissions from the initial pass.

| Precision Improvement                             | Recall Improvement                             |
| -------------------------------------------------- | ---------------------------------------------- |
| ![Precision Chart](docs/sneaker_exp_precision.png) | ![Recall Chart](docs/sneaker_exp_recall.png) |

## Project Structure

```
.
├── data/                  # Input datasets, including human labels and UMS definitions
├── docs/                  # Documentation and image assets for README
├── logs/                  # Directory for log files from each run
├── notebooks/             # Jupyter notebooks for **preparing data**
├── scripts/               # Main execution scripts (run.sh, downloaders, etc.)
├── system_prompts/        # System prompt templates for the LLM
├── user_prompts/          # User prompt templates for the LLM
└── veritasllm/            # Core Python source code for the framework
    ├── data.py            # Data loading and preparation logic
    ├── llm.py             # LLM loading (vLLM) and generation functions
    ├── eval.py            # Logic for scoring and evaluation
    ├── prompt.py          # Prompt construction and formatting
    ├── utils.py           # General utility functions
    └── main_self_refine.py  # The main script orchestrating the workflow
```

## How to Contribute

[Provide guidelines here for how others on your team can contribute, e.g., how to add new aspects, new categories, or new models.]

---
*Last updated: July 2025*
```
