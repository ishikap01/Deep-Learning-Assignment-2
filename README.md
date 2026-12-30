# Deep Learning – Assignment 2
### Small Models and Attention | ES 667

**IIT Gandhinagar**

This repository contains my implementation of Assignment 2 for the Deep Learning (ES 667) course. The assignment explores label smoothing, character-level language modelling, self-attention with causal masking, and Vision Transformers through small-scale experiments using PyTorch.

## 📌 Assignment Overview

The assignment consists of four questions, each worth 5 marks, covering the following concepts:

| Question | Topic | Key Concepts |
|---|---|---|
| Q1 | Softer Targets | Label Smoothing, Model Confidence |
| Q2 | Predict the Next Letter | Character-Level Language Modelling, Embeddings, Temperature Sampling |
| Q3 | Causal Mask in Self-Attention | Attention Scores, Causal Masking, Information Leakage |
| Q4 | Image Patches and Positions | Vision Transformers, Patch Embeddings, Positional Embeddings |

## 🛠️ Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Torchvision
- Google Colab

## 📖 Implementation and Results

### Q1. Softer Targets – Label Smoothing

Trained two Multi-Layer Perceptron (MLP) models on FashionMNIST using identical initial weights:

- **Hard Targets:** CrossEntropyLoss with label smoothing = 0.0
- **Soft Targets:** CrossEntropyLoss with label smoothing = 0.1

Both models were trained using Adam with a learning rate of 0.001, batch size of 128, and 10 epochs.

**Results:**

| Metric | Hard Targets | Soft Targets |
|---|---:|---:|
| Selected Epoch | 8 | 8 |
| Test Accuracy | 82.26% | 82.48% |
| Mean Confidence | 0.8070 | 0.7145 |
| Test Loss | 0.5069 | 0.5838 |

**Observation:** Label smoothing reduced the model's mean prediction confidence while maintaining almost the same accuracy. The confidence histograms show that the soft-target model produces fewer extremely confident predictions.

### Q2. Predict the Next Letter – Character-Level Language Modelling

Built a character-level neural network to predict the next character in a name using the previous three characters as context.

**Model Architecture:**
- Embedding layer: 27 × 2
- Input context: 3 characters
- Hidden layer: 32 neurons with ReLU activation
- Output layer: 27 possible characters

The model was trained using Adam, a learning rate of 0.001, batch size of 256, and 20 epochs.

**Results:**

| Metric | Result |
|---|---:|
| Selected Epoch | 20 |
| Validation Loss | 2.2883 |
| Test Loss | 2.3217 nats/token |

**Name Generation:**

Generated names using greedy decoding and temperature-based sampling at three different temperatures:

- Temperature 0.5
- Temperature 1.0
- Temperature 2.0

**Observation:** Greedy decoding consistently generates the same name because it always selects the character with the highest logit. Lower temperatures produce more concentrated sampling, while higher temperatures allow more diverse and less predictable character combinations.

### Q3. What Does the Causal Mask Do?

Implemented self-attention manually using three token vectors and identity matrices for query, key, value, and output projections.

Compared attention with and without a causal mask and examined how changing a future token affects previous token representations.

**Results:**

| Mask Setting | Largest Absolute Change in First Two Updated Rows |
|---|---:|
| Without Causal Mask | 2.844011 |
| With Causal Mask | 0.000000 |

**Observation:** Without a causal mask, earlier tokens can attend to future tokens, allowing changes in future inputs to affect their representations. The causal mask prevents this by assigning zero attention weight to future positions, ensuring that earlier tokens remain unaffected.

### Q4. Image Patches and Positions – Vision Transformer

Implemented a small Vision Transformer (ViT)-like architecture for FashionMNIST classification.

**Model Architecture:**
- 4 × 4 non-overlapping image patches
- 49 patches per image
- Patch embedding dimension: 32
- Learned CLS token
- Optional positional embeddings (50 × 32)
- One Transformer block with two attention heads
- MLP layer: 32 → 64 → 32 with GELU
- Final classification layer: 10 classes

Trained two variants using identical initial weights:

1. **With Positional Embeddings:** Uses learned positional information for each patch.
2. **Without Positional Embeddings:** Processes patch embeddings without positional information.

Both models were trained using AdamW with a learning rate of 0.001, weight decay of 0.01, batch size of 128, and 10 epochs.

**Original Test Results:**

| Metric | With Positions | Without Positions |
|---|---:|---:|
| Selected Epoch | 10 | 9 |
| Test Accuracy | 76.73% | 60.93% |

**Patch-Shuffled Test Results:**

| Model | Test Accuracy After Shuffling |
|---|---:|
| With Positional Embeddings | 17.98% |
| Without Positional Embeddings | 60.93% |

**Observation:** The model without positional embeddings preserves its predictions when whole image patches are rearranged because it does not use spatial position information. In contrast, the model with positional embeddings relies on the relationship between patches and their spatial locations, resulting in a significant drop in accuracy when patches are shuffled.

## 📂 Repository Contents

- `Deep Learning assignment 2.ipynb` – Jupyter Notebook containing the complete implementation, model training, experiments, visualizations, and observations.
- `README.md` – Assignment overview, implementation details, and experimental results.

## ▶️ How to Run

1. Open the notebook using Google Colab.
2. Run the setup and data-loading cells.
3. Execute the notebook cells sequentially to reproduce the experiments.
4. Ensure the required datasets and dependencies are available.
5. The notebook contains the training outputs, evaluation results, plots, and visualizations.

## 🤖 AI Tools Used

LLMs were used to make plots and GIFs more user-friendly and understandable, and to review the code for potential errors.

---

**Course:** ES 667 – Deep Learning  
**Institute:** IIT Gandhinagar  
**Assignment:** 2 – Small Models and Attention
