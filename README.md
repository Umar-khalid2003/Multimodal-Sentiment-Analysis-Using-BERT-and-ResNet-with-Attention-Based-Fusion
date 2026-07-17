# Multimodal Sentiment Analysis using BERT and ResNet-18

## 📌 Overview

This project implements a **Multimodal Sentiment Analysis System** that combines textual and visual information to classify sentiment into:

- Positive 😊
- Neutral 😐
- Negative 😞
  

Traditional sentiment analysis relies solely on text, which often misses contextual information present in images. This project leverages both modalities using deep learning to improve sentiment understanding.

---

## 🚀 Features

- Text feature extraction using **BERT (bert-base-uncased)**
- Image feature extraction using **ResNet-18**
- Attention-based multimodal fusion
- Three-class sentiment classification
- Early stopping and learning rate scheduling
- Support for GPU training
- Evaluation using Accuracy and Weighted F1 Score

---

## 🏗️ Model Architecture

### Text Branch
- Pretrained BERT (bert-base-uncased)
- Generates 768-dimensional text embeddings

### Image Branch
- Pretrained ResNet-18
- Final classification layer removed
- Generates 512-dimensional image embeddings

### Fusion Layer
- Linear projection of text and image features
- Multi-Head Attention mechanism
- Feature concatenation

### Classification Head
```

Linear(512) → ReLU → Dropout(0.3) → Linear(128) → Output(3 Classes)

```

---

## 📂 Dataset

### MVSA-Single Dataset

The project uses the **MVSA-Single** dataset containing image-text pairs annotated with sentiment labels.

Dataset Characteristics:

- ~16,000 multimodal samples
- Image + Text pairs
- Three sentiment classes:
  - Positive
  - Neutral
  - Negative

---

## 🛠️ Technologies Used

| Category | Technology |
|-----------|------------|
| Language | Python |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers |
| Computer Vision | Torchvision |
| Model | BERT |
| CNN Backbone | ResNet-18 |
| Optimization | AdamW |
| Evaluation | Scikit-learn |

---

## 📁 Project Structure

```text
Multimodal-Sentiment-Analysis/
│
├── dataset/
│   ├── images/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
├── models/
│   └── multimodal_model.py
│
├── train.py
├── evaluate.py
├── requirements.txt
├── README.md
└── checkpoints/
```

---

## ⚙️ Hyperparameters

```python
MAX_LEN = 64
IMG_SIZE = 128

BATCH_SIZE = 16
EPOCHS = 10

PROJ_DIM = 256

LR_HEAD = 1e-4
WEIGHT_DECAY = 1e-2

NUM_CLASSES = 3
```

---

## 📊 Results

| Metric | Score |
|----------|--------|
| Accuracy | 73.56% |
| Weighted F1 Score | 70%+ |

The multimodal approach outperformed text-only and image-only baselines by leveraging complementary information from both modalities.

---

## 🔍 Training Strategy

### Data Processing

#### Text Processing
- Lowercasing
- Tokenization using BERT tokenizer
- Padding and truncation

#### Image Processing
- Resize to 128×128
- Normalization
- Random Horizontal Flip (training only)

### Optimization

- Optimizer: AdamW
- Loss Function: CrossEntropyLoss
- Scheduler: ReduceLROnPlateau
- Early Stopping

---

## 📈 Future Improvements

- Replace ResNet-18 with Vision Transformer (ViT)
- Fine-tune BERT and ResNet jointly
- Use Cross-Modal Transformers
- Handle class imbalance with weighted loss
- Experiment with CLIP embeddings
- Deploy as a web application

---

## 🎯 Applications

- Social Media Monitoring
- Brand Sentiment Analysis
- Product Review Analysis
- Multimodal Opinion Mining
- Marketing Analytics

---

## 📚 References

1. Devlin et al. (2018) - BERT: Pre-training of Deep Bidirectional Transformers.
2. He et al. (2016) - Deep Residual Learning for Image Recognition.
3. MVSA Dataset: Multimodal Twitter Sentiment Analysis.

---

## 👨‍💻 Author

**Muhammad Umar Khalid**

Data Science Student | AI & Machine Learning Enthusiast

Skills:
- Machine Learning
- Deep Learning
- NLP
- Computer Vision
- Generative AI
- Retrieval-Augmented Generation (RAG)

---

## ⭐ Acknowledgments

Special thanks to:
- Hugging Face
- PyTorch
- MVSA Dataset Authors
- FAST-NUCES
