# Ticket Flow - Technical Documentation

## 1. Overview

**Task:** Multi-class text classification  
**Domain:** IT Support Ticket Classification  
**Input:** Ticket subject and description  
**Output:** Predicted support category and class probabilities  
**Number of classes:** 8

The final model is based on `distilbert-base-uncased` and was fine-tuned for IT support ticket classification.

## 2. Dataset

The original dataset is balanced with augmented.csv 

**original:**
https://huggingface.co/datasets/saketgarodia1/IT-service-topic-classification-data

**Dataset ID:** `saketgarodia1/IT-service-topic-classification-data`

The dataset contains 47,837 records and 8 target classes.

| Class | Samples |
|---|---:|
| Hardware | 13,617 |
| HR Support | 10,915 |
| Access | 7,125 |
| Miscellaneous | 7,060 |
| Storage | 2,777 |
| Purchase | 2,464 |
| Internal Project | 2,119 |
| Administrative rights | 1,760 |
| **Total** | **47,837** |

### Data preprocessing

- Ticket text is used as the model input.
- Missing and empty records are checked.
- Exact duplicates are checked.
- Text embeddings are generated using `all-MiniLM-L6-v2`.
- Cosine similarity is used to identify semantically similar tickets.
- Similar tickets are assigned to the same group to reduce data leakage.

### Dataset split

The final dataset was divided using `StratifiedGroupKFold`.

| Split | Samples |
|---|---:|
| Training | 34,002 |
| Validation | 6,722 |
| Test | 7,113 |
| **Total** | **47,837** |

**Split parameters:**
- Number of folds: 7
- Shuffle: True
- Random state: 42
- Training: 5 folds
- Validation: 1 fold
- Test: 1 fold

No semantic groups overlap between the training, validation, and test sets.

## 3. Model Architecture

**Base model:** `distilbert-base-uncased`

**Architecture:** DistilBERT + Classification Head

The model uses the pretrained DistilBERT encoder and a classification head with 8 output classes.

The classification pipeline:

1. Tokenization of input text.
2. DistilBERT text encoding.
3. Classification head.
4. Softmax probability calculation.
5. Predicted class selection.

The trained model is uploaded and hosted on Hugging Face
https://huggingface.co/chichimi/distilbert_ticket_classificator

### Model parameters

| Parameter | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Architecture | DistilBERT for Sequence Classification |
| Number of classes | 8 |
| Maximum sequence length | 256 |
| Batch size | 32 |
| Epochs | 3 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Scheduler | Linear with warmup |
| Warmup ratio | 10% |
| Random seed | 42 |
| Trainable parameters | 66,959,624 |
| Device used | CUDA GPU |

The model was fully fine-tuned. All model parameters were trainable during training.

## 4. Baseline Model Comparison

The following models were evaluated on the validation set.

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| TF-IDF + LinearSVC | 0.8657 | 0.8649 | 0.8658 |
| TF-IDF + Logistic Regression | 0.8608 | 0.8621 | 0.8613 |
| Word + Char TF-IDF + LinearSVC | 0.8637 | 0.8662 | 0.8639 |
| **DistilBERT** | **0.8759** | **0.8695** | **0.8760** |

DistilBERT achieved the best validation accuracy and weighted F1-score.

## 5. Final Test Metrics

The final model was evaluated on 7,113 test samples.

| Metric | Score |
|---|---:|
| Accuracy | 0.8747 |
| Macro-F1 | 0.8662 |
| Weighted-F1 | 0.8747 |

### Per-class performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Access | 0.90 | 0.90 | 0.90 |
| Administrative rights | 0.74 | 0.76 | 0.75 |
| HR Support | 0.89 | 0.90 | 0.89 |
| Hardware | 0.86 | 0.87 | 0.87 |
| Internal Project | 0.88 | 0.82 | 0.85 |
| Miscellaneous | 0.85 | 0.83 | 0.84 |
| Purchase | 0.93 | 0.91 | 0.92 |
| Storage | 0.91 | 0.92 | 0.92 |

## 6. Model Adaptation

An additional fine-tuning experiment was performed using an adaptation dataset.

**Adaptation dataset:**
- 3,200 original training examples.
- 800 additional examples.
- 100 additional examples per class.
- Total: 4,000 examples.

**Adaptation parameters:**

| Parameter | Value |
|---|---|
| Base model | Previously fine-tuned DistilBERT |
| Optimizer | AdamW |
| Learning rate | 5e-6 |
| Weight decay | 0.01 |
| Batch size | 32 |
| Epochs | 3 |
| Maximum sequence length | 256 |
| Scheduler | Linear with warmup |
| Warmup ratio | 10% |

### Diagnostic evaluation

The original and adapted models were evaluated on the same 32-ticket diagnostic set.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Original DistilBERT | 0.5938 | 0.5786 |
| Adapted DistilBERT | 0.8438 | 0.8414 |

**Note:** The diagnostic set contains only 32 examples. These results demonstrate performance on this specific set and should not be interpreted as general test performance.

## 7. Prediction Output

The model produces:

- Predicted support category.
- Softmax probability for each of the 8 classes.
- Maximum class probability as the prediction confidence score.

The confidence score represents the model's estimated probability distribution. It is not a guarantee that the prediction is correct.

## 8. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | DistilBERT model and tokenizer |
| Hugging Face Datasets | Dataset loading |
| Scikit-learn | Baseline models and evaluation |
| Sentence Transformers | Semantic embeddings |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Matplotlib | Visualization |
| Jupyter Notebook | Experiment environment |

## 9. Repository Structure

```text
ticket-flow/
│
├── notebooks/
│   ├── NLP_ticket_classificator_1.ipynb
│   ├── NLP_ticket_classificator_2.ipynb
│   └── NLP_ticket_classificator_3_final.ipynb
│
├── data/
│   └── augmentation.csv
│
├── README.md
└── requirements.txt
```

## 10. Dataset and Model Access

The original dataset is available on Hugging Face:

https://huggingface.co/datasets/saketgarodia1/IT-service-topic-classification-data

The base pretrained model is available at:

https://huggingface.co/distilbert/distilbert-base-uncased

The model is fine-tuned in the final notebook. The adaptation experiment uses `augmentation.csv`.

