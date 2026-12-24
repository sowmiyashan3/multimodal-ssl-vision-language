# Multimodal Self-Supervised Vision–Language Embeddings

This project implements a **CLIP-style multimodal learning pipeline** that learns aligned embeddings between images and text captions using **contrastive self-supervised learning**.

The model is trained on image–caption pairs from the **Conceptual Captions dataset** and produces a shared embedding space where an image and the caption that describes it end up close together. I then use those embeddings to build a **FAISS-based vector search system**, so images can be retrieved by the meaning of a caption and not by keywords or tags.

---

## Architecture

The system follows a **dual-encoder architecture**, with one encoder for images and one for text:

![Architecture diagram: S3 data flows to an EC2 GPU instance for contrastive training, then into evaluation and FAISS retrieval](docs/architecture.png)

- **Image encoder:** Vision Transformer (ViT-B/16), starting from ImageNet weights with the classifier removed
- **Text encoder:** BERT (`bert-base-uncased`), using the `[CLS]` token as the caption representation
- **Projection layers:** one linear layer per encoder that maps both outputs into the same 768-dimensional space
- **Learnable temperature:** controls how sharply the model separates matching pairs from non-matching ones

---

## How It Works

1. **Data Ingestion**
   - Image–caption pairs are stored in AWS S3 and downloaded to the EC2 instance
   - CSV files link every image to its caption

2. **Contrastive Training**
   - Each batch of images and captions is encoded into two sets of normalized embeddings
   - The similarity between every image and every caption in the batch is computed
   - A **symmetric InfoNCE loss** pulls the matching pairs together and pushes all the other combinations apart
   - No class labels are needed, because the pairing itself is the supervision
   - A checkpoint is saved after every epoch and backed up to S3, and training can resume from the latest one

3. **Embedding Generation**
   - The trained model encodes the validation set of 10,591 image–caption pairs

4. **Evaluation**
   - Every caption is compared with every image, and the rank of the correct match is measured with **Recall@K, mAP, and nDCG**
   - A baseline script runs the same retrieval with the pretrained ViT and BERT before any contrastive training

5. **Vector Search**
   - Image embeddings are stored in a **FAISS IVF index** with 100 clusters
   - A caption query searches only the 10 closest clusters instead of comparing against every image

---

## Results

Retrieval on the validation set, where each query has to find its one correct match among 10,591 candidates:

| Metric | Image → Caption | Caption → Image |
| --- | --- | --- |
| Recall@1 | 14.9% | 15.1% |
| Recall@5 | 34.3% | 34.3% |
| Recall@10 | 44.4% | 44.6% |
| mAP | 0.245 | 0.247 |
| nDCG@10 | 0.282 | 0.284 |

For caption-to-image search, the FAISS index reaches a Recall@10 of **43.5%**, compared with 44.6% for exact search, so very little accuracy is lost by searching only a part of the index.

---

## What's in This Repository

```
├── multimodal_ssl/              Shared code
│   ├── config.py                Paths, S3 locations, and settings
│   ├── dataset.py               Image–caption dataset and image transforms
│   ├── model.py                 Dual-encoder model (ViT + BERT)
│   ├── losses.py                Symmetric InfoNCE loss
│   ├── metrics.py               Recall@K, mAP, and nDCG
│   └── storage.py               S3 upload and download helpers
├── training/
│   └── train.py                 Contrastive training with checkpointing
├── evaluation/
│   ├── compute_embeddings.py    Encodes the validation set
│   ├── evaluate.py              Retrieval metrics and latency
│   └── baseline_eval.py         Pretrained ViT + BERT baseline
├── retrieval/
│   ├── build_faiss_index.py     Builds the FAISS IVF index
│   ├── search_faiss.py          Measures search latency and recall
│   └── faiss.index              Index of the validation images
├── scripts/
│   ├── download_from_s3.py      Downloads the images and training CSV
│   └── clean_csv.py             Drops validation rows with missing images
├── data/
│   ├── cc_1m_split_val.csv      Validation captions
│   └── val_embeddings.pt        Validation embeddings from the trained model
└── docs/                        Architecture diagram
```

---

## Tech Stack

- **Deep learning:** PyTorch, Torchvision, HuggingFace Transformers
- **Vector search:** FAISS
- **Data:** Pandas, NumPy, Pillow
- **Infrastructure:** AWS EC2 GPU instances for training, AWS S3 for data and checkpoints

---

## Applications

The same approach can be used for:

- semantic image search
- multimodal recommendation systems
- visual search engines
- multimodal retrieval-augmented generation (RAG)
- zero-shot image classification

---

## Author

**Sowmiya Shanmugamurthy**  
Master's in Computer Science  
University of Texas at Dallas
