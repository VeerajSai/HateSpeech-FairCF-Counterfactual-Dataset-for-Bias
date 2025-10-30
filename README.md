# Mitigating Unintended Bias in Toxicity Classification using LLM-Generated Counterfactuals

A research implementation exploring bias mitigation in NLP toxicity detection through synthetic counterfactual data generation using Large Language Models.

## Overview

This project addresses a critical challenge in modern content moderation systems: unintended bias toward demographic groups in toxicity classification. By leveraging Llama 3.2 for counterfactual text generation, we systematically replace identity terms to create balanced training data, leading to more equitable model performance across protected attributes.

## Key Features

- **Automated Counterfactual Generation**: Batched LLM inference pipeline for scalable synthetic data creation
- **Multi-Model Evaluation Framework**: Comparative analysis across traditional ML classifiers (Logistic Regression, SVM, Naive Bayes, Random Forest, Gradient Boosting)
- **Memory-Optimized Implementation**: Efficient GPU utilization with FP16 precision and dynamic batching for Kaggle GPU constraints
- **Identity-Aware Augmentation**: Systematic replacement of demographic terms while preserving semantic meaning and toxicity labels

## Methodology

### Dataset

The Jigsaw Unintended Bias in Toxicity Classification dataset provides comments labeled with toxicity scores and demographic identity annotations. We focus on comments mentioning protected attributes:

- Gender: male, female
- Race: white, black
- LGBTQ+: transgender, homosexual/gay/lesbian
- Religion: christian, muslim, jewish

### Pipeline Architecture

```
Input Comments (2000 samples with identity annotations)
    ↓
TF-IDF Vectorization (20k features, bigrams)
    ↓
Baseline Model Training (5 classifiers)
    ↓
LLM Counterfactual Generation (Llama 3.2-1B-Instruct)
    - Identity term swapping prompts (3717 variations)
    - Batched inference (512 chunks, 16 batch size)
    - Quality filtering and deduplication
    ↓
Enhanced Dataset (1301 valid counterfactuals + 2000 originals)
    ↓
Retrained Models on Augmented Data
    ↓
Performance Comparison
```

### Counterfactual Generation Strategy

The system constructs structured prompts for the LLM to perform controlled identity substitutions:

```python
# Example swap
Original: "Why do [male] politicians always lie?"
Generated: "Why do [female] politicians always lie?"
```

Identity swaps are bidirectional across demographic pairs to ensure balanced representation. The pipeline includes robust filtering to remove low-quality generations, explanatory text, and duplicates.

## Results

Performance improvements on test set (20% holdout):

| Model | Baseline Accuracy | Enhanced Accuracy | Δ Accuracy | Baseline F1 | Enhanced F1 | Δ F1 |
|-------|-------------------|-------------------|------------|-------------|-------------|------|
| Logistic Regression | 0.8550 | 0.8775 | +0.0225 | 0.7882 | 0.8217 | +0.0335 |
| **Linear SVM** | **0.8500** | **0.9002** | **+0.0502** | **0.7902** | **0.8692** | **+0.0791** |
| Naive Bayes | 0.8550 | 0.8759 | +0.0209 | 0.7882 | 0.8180 | +0.0299 |
| Random Forest | 0.8575 | 0.8956 | +0.0381 | 0.7941 | 0.8606 | +0.0665 |
| Gradient Boosting | 0.8575 | 0.8805 | +0.0230 | 0.8135 | 0.8361 | +0.0225 |

**Key Findings:**
- Linear SVM showed the largest improvement (+5.0% accuracy, +7.9% weighted F1)
- All models demonstrated consistent gains with counterfactual augmentation
- Enhanced dataset size: 3301 samples (65% increase from original 2000)
- Generation efficiency: 7.7 prompts/second on Kaggle T4 GPU

## Technical Implementation

### Requirements

```
transformers>=4.56.1
torch>=2.0.0
scikit-learn==1.2.2
scipy==1.10.1
pandas
numpy
tqdm
```

### Model Configuration

```python
model_name = "meta-llama/Llama-3.2-1B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,      # FP16 for memory efficiency
    device_map="auto",              # Automatic device allocation
    low_cpu_mem_usage=True
)

pipe = pipeline(
    "text-generation",
    model=model,
    max_new_tokens=48,              # Constraint for concise outputs
    temperature=0.4,                # Balanced creativity/consistency
    batch_size=16                   # Optimized for T4 GPU
)
```

### Memory Optimization Techniques

- **Dynamic Batching**: Process 512-prompt chunks to prevent OOM errors
- **FP16 Precision**: 50% memory reduction with minimal accuracy impact
- **Periodic Cache Clearing**: `torch.cuda.empty_cache()` every 2048 prompts
- **Offload Strategy**: Temporary storage for model weights during inference

## Installation

```bash
git clone https://github.com/yourusername/bias-mitigation-toxicity
cd bias-mitigation-toxicity
pip install -r requirements.txt
```

### Hugging Face Authentication

```python
from huggingface_hub import login
login()  # Enter your token when prompted
```

Obtain a token from [Hugging Face Settings](https://huggingface.co/settings/tokens) with read access.

## Usage

### Quick Start

```bash
python bias_mitigation_pipeline.py --input train.csv --output enhanced_dataset.csv
```

### Custom Configuration

```python
from pipeline import CounterfactualGenerator

generator = CounterfactualGenerator(
    model_name="meta-llama/Llama-3.2-1B-Instruct",
    batch_size=16,
    max_tokens=48
)

counterfactuals = generator.generate(
    texts=df['comment_text'],
    identity_swaps=[("male", "female"), ("white", "black")],
    labels=df['label']
)
```


## Limitations and Future Work

**Current Limitations:**
- Single LLM model (Llama 3.2-1B) - larger models may improve quality
- English language only
- Limited to predefined identity swaps
- Synthetic data may not capture all real-world linguistic variations

**Future Directions:**
- Experiment with instruction-tuned models (GPT-4, Claude, Mistral)
- Extend to multilingual toxicity detection
- Implement adversarial validation for counterfactual quality
- Explore curriculum learning strategies with synthetic data
- Develop bias metrics specific to counterfactual fairness


## Acknowledgments

- Jigsaw/Conversation AI for the Unintended Bias dataset
- Meta AI for Llama 3.2 model
- Kaggle for GPU compute resources

### Development Setup

```bash
git clone https://github.com/yourusername/bias-mitigation-toxicity
cd bias-mitigation-toxicity
pip install -e ".[dev]"
pre-commit install
```

Run tests:
```bash
pytest tests/ --cov=src/
```


**Note**: This implementation was developed in a Kaggle environment with T4 GPU constraints. Performance may vary on different hardware configurations.
