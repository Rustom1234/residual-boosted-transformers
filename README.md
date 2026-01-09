# Ensemble Boosted Transformers

**Author:** Rustom Dubash

## Overview

This repository implements and compares two approaches to text classification using transformer-based architectures:

1. **Residual Boosting with Weak Transformers**: An ensemble of small transformer models trained iteratively on prediction residuals, inspired by gradient boosting
2. **Strong Transformer Baseline**: A single larger transformer model with comparable parameter count to the ensemble

The code provides a complete experimental framework for training, evaluation, and error analysis with automatic confusion matrix visualization.

## Research Paper

The full research paper describing this work is available in [`paper/research_paper.pdf`](paper/research_paper.pdf).

## Key Features

- **Residual Boosting Implementation**: Trains an ensemble of weak transformer models using gradient boosting principles, where each model learns to predict the residual errors of the ensemble
- **Automatic Model Sizing**: Dynamically configures the strong baseline model to match the total parameter count of the ensemble (rounds × weak model parameters)
- **Comprehensive Error Analysis**: 
  - Confusion matrices with normalized visualization
  - Classification reports with precision, recall, and F1 scores
  - Confidence analysis for correct vs. incorrect predictions
  - High-confidence error examples with text snippets
- **Multi-Dataset Support**: Pre-configured for Yelp Polarity Reviews and GLUE MNLI datasets
- **Automatic Visualization**: Generates and saves high-resolution confusion matrix plots

## Architecture Details

### Weak Transformer (for Ensemble)
- **Embedding Dimension**: 64
- **Feed-Forward Dimension**: 128
- **Attention Heads**: 4
- **Transformer Layers**: 1
- **Dropout Rate**: 0.1
- **Output**: Linear activation for residual regression

### Strong Transformer (Baseline)
- **Embedding Dimension**: Auto-sized (typically 128+)
- **Feed-Forward Dimension**: Auto-sized (typically 256+)
- **Attention Heads**: Auto-sized (typically 4-8)
- **Transformer Layers**: Auto-sized (typically 2-4)
- **Dropout Rate**: 0.2
- **Output**: Softmax activation for classification

### Training Configuration
- **Boosting Rounds**: 5
- **Learning Rate (Boosting)**: 0.5
- **Batch Size**: 256
- **Epochs (Weak Models)**: 3
- **Epochs (Strong Model)**: 10 (with early stopping)
- **Max Sequence Length**: 256 tokens
- **Vocabulary Size**: 30,000

## Requirements

### Core Dependencies
```
tensorflow==2.19.1
tensorflow-datasets
scikit-learn
matplotlib
numpy
```

### Tested Hardware Configuration
- **GPU**: NVIDIA RTX A4000 (16GB VRAM)
- **CUDA Version**: 12.2
- **Driver Version**: 535.274.02
```
+---------------------------------------------------------------------------------------+
| NVIDIA-SMI 535.274.02             Driver Version: 535.274.02   CUDA Version: 12.2     |
|-----------------------------------------+----------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |         Memory-Usage | GPU-Util  Compute M. |
|                                         |                      |               MIG M. |
|=========================================+======================+======================|
|   0  NVIDIA RTX A4000               On  | 00000000:01:00.0 Off |                  Off |
| 41%   34C    P8              16W / 140W |     11MiB / 16376MiB |      0%      Default |
|                                         |                      |                  N/A |
+-----------------------------------------+----------------------+----------------------+
```

## Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/residual-boosted-transformers.git
cd ensemble-boosted-transformers

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Basic Training

Simply run the main script to train both models on Yelp Polarity and MNLI datasets:
```bash
python main.py
```

This will:
1. Load and preprocess the datasets
2. Train the ensemble of weak transformers with residual boosting
3. Train the strong baseline transformer
4. Generate comprehensive error analysis
5. Save confusion matrix visualizations as PNG files

### Output Files

The script generates several output files:

**Model Checkpoints:**
- `strong_transformer_best_yelp.keras`
- `strong_transformer_best_mnli.keras`

**Confusion Matrix Visualizations:**
- `yelp_boosted_weak_ensemble_val_cm_norm.png`
- `yelp_strong_transformer_val_cm_norm.png`
- `yelp_boosted_weak_ensemble_test_cm_norm.png`
- `yelp_strong_transformer_test_cm_norm.png`
- `mnli_boosted_weak_ensemble_val_cm_norm.png`
- `mnli_strong_transformer_val_cm_norm.png`
- `mnli_boosted_weak_ensemble_test_cm_norm.png`
- `mnli_strong_transformer_test_cm_norm.png`

### Customization

You can modify key hyperparameters at the top of `main.py`:
```python
# Training configuration
rounds = 5              # Number of boosting rounds
learning_rate = 0.5     # Boosting learning rate
batch_size = 256        # Batch size for training
epochs_weak = 3         # Epochs per weak model
epochs_strong = 10      # Epochs for strong model

# Architecture configuration
embed_dim_weak = 64     # Weak model embedding dimension
ff_dim_weak = 128       # Weak model feed-forward dimension
num_heads_weak = 4      # Weak model attention heads
num_layers_weak = 1     # Weak model transformer layers
```

## Methodology

### Residual Boosting Algorithm

1. **Initialize**: Start with zero predictions for all samples
2. **For each boosting round**:
   - Compute current ensemble predictions (softmax of accumulated logits)
   - Calculate residuals: `residual = one_hot_labels - current_predictions`
   - Train a weak transformer to predict these residuals (MSE loss)
   - Add scaled predictions to ensemble: `logits += learning_rate × weak_model_output`
3. **Final Predictions**: Convert accumulated logits to probabilities via softmax

### Strong Model Auto-Sizing

The strong baseline model is automatically configured to match the ensemble's parameter budget:
- **Target Parameters**: `rounds × weak_model_parameters`
- **Search Space**: Grid search over embedding dimensions, attention heads, feed-forward multipliers, and layer counts
- **Selection**: Configuration with minimum absolute difference from target parameter count

## Datasets

### Yelp Polarity Reviews
- **Task**: Binary sentiment classification
- **Classes**: Negative (0), Positive (1)
- **Training**: 120,000 samples (150K split 80/20)
- **Validation**: 30,000 samples
- **Test**: 30,000 samples

### GLUE MNLI (Multi-Genre Natural Language Inference)
- **Task**: Textual entailment classification
- **Classes**: Entailment (0), Neutral (1), Contradiction (2)
- **Training**: 200,000 samples
- **Validation**: Matched subset (~10K samples)
- **Test**: Mismatched subset (~10K samples)
- **Input Format**: `premise [SEP] hypothesis`

## Experimental Results

The script outputs comprehensive performance metrics including:

- **Parameter Count Analysis**: Comparison of weak model, target, and strong model parameters
- **Accuracy Metrics**: Validation and test accuracy for both approaches
- **Per-Round Performance**: Ensemble accuracy after each boosting round
- **Confusion Matrices**: Visual and numerical confusion matrices
- **Classification Reports**: Precision, recall, F1-score per class
- **Confidence Analysis**: Mean confidence for correct vs. incorrect predictions
- **Error Examples**: High-confidence misclassifications with text snippets

### Sample Output Structure
```
[yelp] PARAMETER COUNT REPORT
[yelp] Weak model params : 2,345,678
[yelp] Target params (rounds*weak) : 11,728,390
[yelp] Strong model params (auto-sized) : 11,654,210
[yelp] Strong / Target ratio : 0.9937
[yelp] Relative difference : 0.63%

[yelp] Final Residual Boosting Ensemble Evaluation
[yelp] Final ensemble val accuracy:  0.9234
[yelp] Final ensemble test accuracy: 0.9187

[yelp] Stronger Transformer Evaluation
[yelp] Strong model val accuracy:  0.9156
[yelp] Strong model test accuracy: 0.9143
```

## Key Implementation Details

- **Positional Encoding**: Learned positional embeddings added to token embeddings
- **Transformer Block**: Multi-head self-attention + feed-forward network with residual connections and layer normalization
- **Text Vectorization**: TensorFlow's `TextVectorization` layer adapted on training data
- **Early Stopping**: Strong model uses validation accuracy with patience=2
- **Model Checkpointing**: Best weights saved based on validation performance

## Error Analysis Features

The error analysis module provides:

1. **Confusion Matrix Visualization**: Normalized heatmaps saved as high-resolution PNG files
2. **Classification Report**: Detailed per-class metrics
3. **Confidence Distribution**: Overall, correct-only, and incorrect-only confidence statistics
4. **Mistake Analysis**: Top-K high-confidence errors with text snippets (configurable, default K=8)

## Performance Considerations

- **Memory Usage**: ~11MB GPU memory at idle, increases during training based on batch size and model size
- **Training Time**: Varies by dataset and hardware; ensemble requires training 5 weak models sequentially
- **Inference**: Ensemble requires 5 forward passes; strong model requires 1 forward pass

## Future Enhancements

Potential extensions to this work:

- [ ] Implement weighted ensemble voting
- [ ] Add support for additional NLP datasets
- [ ] Experiment with different boosting learning rates
- [ ] Implement ensemble distillation
- [ ] Add calibration metrics (ECE calculation is implemented but not displayed)
- [ ] Support for custom datasets via CSV/JSON
- [ ] Hyperparameter tuning via grid search or Bayesian optimization

## Citation

If you use this code in your research, please cite:
```bibtex
@software{dubash2025ensemble,
  author = {Dubash, Rustom},
  title = {Residual Boosted Transformers On Text Classification},
  year = {2025},
  url = {https://github.com/Rustom1234/residual-boosted-transformers}
}
```


---

**Note**: This implementation is for research and educational purposes. Performance may vary based on hardware, random seeds, and dataset characteristics.