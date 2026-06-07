"""
MVSA-Single Preprocessing Pipeline
Dataset structure:
    MVSA_Single/
        data/          → {id}.jpg  +  {id}.txt
        labelResultAll.txt  → ID \t text,image  (e.g.  1 \t neutral,positive)
"""

import os
import re
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import BertTokenizer


# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
DATA_DIR    = "MVSA_Single/data"
LABEL_FILE  = "MVSA_Single/labelResultAll.txt"
OUT_DIR     = "MVSA_Single/processed"

BERT_MODEL  = "bert-base-uncased"
MAX_LEN     = 128
IMG_SIZE    = 224
IMG_MEAN    = [0.485, 0.456, 0.406]
IMG_STD     = [0.229, 0.224, 0.225]
LABEL_MAP   = {"negative": 0, "neutral": 1, "positive": 2}
BATCH_SIZE  = 32
NUM_WORKERS = 2
SEED        = 42

os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  STEP 1 — Load Labels
# ─────────────────────────────────────────────
def load_labels(label_file):
    """
    Parses labelResultAll.txt:
        Header: ID \t text,image
        Rows:   1  \t neutral,positive
    Returns a DataFrame with: id, text_label, image_label, fusion_label
    Fusion rule: if text == image → use it; else → use text label.
    """
    records = []
    valid   = {"positive", "neutral", "negative"}

    with open(label_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip().replace("\r", "")
            if i == 0 or not line:          # skip header row
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            sid    = int(parts[0])
            labels = parts[1].split(",")
            if len(labels) < 2:
                continue
            text_lbl  = labels[0].strip().lower()
            image_lbl = labels[1].strip().lower()
            if text_lbl not in valid or image_lbl not in valid:
                continue
            fusion_lbl = text_lbl if text_lbl == image_lbl else text_lbl
            records.append({
                "id":           sid,
                "text_label":   text_lbl,
                "image_label":  image_lbl,
                "fusion_label": fusion_lbl,
            })

    df = pd.DataFrame(records)
    print(f"[Step 1] Loaded {len(df)} labelled samples")
    return df


# ─────────────────────────────────────────────
#  STEP 2 — Resolve File Paths
# ─────────────────────────────────────────────
def resolve_paths(df, data_dir):
    """
    Adds txt_path and img_path columns.
    Drops any sample whose .txt or .jpg/.png is missing.
    """
    txt_paths, img_paths = [], []

    for _, row in df.iterrows():
        sid      = row["id"]
        txt_path = os.path.join(data_dir, f"{sid}.txt")
        img_path = os.path.join(data_dir, f"{sid}.jpg")
        if not os.path.exists(img_path):
            img_path = os.path.join(data_dir, f"{sid}.png")
        if not os.path.exists(txt_path) or not os.path.exists(img_path):
            txt_paths.append(None)
            img_paths.append(None)
        else:
            txt_paths.append(txt_path)
            img_paths.append(img_path)

    df = df.copy()
    df["txt_path"] = txt_paths
    df["img_path"] = img_paths
    before = len(df)
    df = df.dropna(subset=["txt_path", "img_path"]).reset_index(drop=True)
    print(f"[Step 2] {len(df)} samples kept | {before - len(df)} dropped (missing files)")
    return df


# ─────────────────────────────────────────────
#  STEP 3 — Text Cleaning
# ─────────────────────────────────────────────
def clean_text(text):
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)    # remove URLs
    text = re.sub(r"@\w+", "", text)                         # remove @mentions
    text = re.sub(r"#(\w+)", r"\1", text)                    # keep hashtag word
    text = text.encode("ascii", "ignore").decode("ascii")    # strip emojis
    text = re.sub(r"[^a-zA-Z0-9\s.,!?'\"]+", " ", text)     # keep alphanum+punct
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_clean_texts(df):
    raw_texts, cleaned_texts = [], []

    for path in df["txt_path"]:
        try:
            raw = open(path, "r", encoding="utf-8", errors="ignore").read().strip()
        except Exception:
            raw = ""
        raw_texts.append(raw)
        cleaned_texts.append(clean_text(raw))

    df = df.copy()
    df["raw_text"]     = raw_texts
    df["cleaned_text"] = cleaned_texts
    before = len(df)
    df = df[df["cleaned_text"].str.len() > 0].reset_index(drop=True)
    print(f"[Step 3] Texts cleaned | {before - len(df)} empty-text samples dropped")
    return df


# ─────────────────────────────────────────────
#  STEP 4 — Encode Labels
# ─────────────────────────────────────────────
def encode_labels(df):
    df = df.copy()
    df["label"] = df["fusion_label"].map(LABEL_MAP)
    print(f"[Step 4] Labels encoded  →  {LABEL_MAP}")
    return df


# ─────────────────────────────────────────────
#  STEP 5 — Train / Val / Test Split (70/15/15)
# ─────────────────────────────────────────────
def split_data(df):
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["fusion_label"], random_state=SEED)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["fusion_label"], random_state=SEED)

    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    print(f"[Step 5] Train:{len(train_df)} | Val:{len(val_df)} | Test:{len(test_df)}")
    return train_df, val_df, test_df


# ─────────────────────────────────────────────
#  STEP 6 — Save Processed CSVs
# ─────────────────────────────────────────────
def save_splits(train_df, val_df, test_df):
    cols = ["id", "cleaned_text", "img_path", "fusion_label", "label"]
    train_df[cols].to_csv(f"{OUT_DIR}/train.csv", index=False)
    val_df[cols].to_csv(f"{OUT_DIR}/val.csv",     index=False)
    test_df[cols].to_csv(f"{OUT_DIR}/test.csv",   index=False)
    print(f"[Step 6] CSVs saved to {OUT_DIR}/")


# ─────────────────────────────────────────────
#  STEP 7 — Image Transforms
# ─────────────────────────────────────────────
def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])
    return train_transform, eval_transform


# ─────────────────────────────────────────────
#  STEP 8 — PyTorch Dataset
# ─────────────────────────────────────────────
class MVSADataset(Dataset):
    """
    Returns per sample:
        input_ids      : (128,)        BERT token ids
        attention_mask : (128,)        BERT attention mask
        image          : (3, 224, 224) normalized image tensor
        label          : int           0=negative 1=neutral 2=positive
    """
    def __init__(self, df, transform):
        self.df        = df.reset_index(drop=True)
        self.transform = transform
        self.tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Text
        enc = self.tokenizer(
            row["cleaned_text"],
            padding        = "max_length",
            truncation     = True,
            max_length     = MAX_LEN,
            return_tensors = "pt",
        )
        input_ids      = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # Image
        image = Image.open(row["img_path"]).convert("RGB")
        image = self.transform(image)

        # Label
        label = torch.tensor(row["label"], dtype=torch.long)

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "image":          image,
            "label":          label,
        }


# ─────────────────────────────────────────────
#  STEP 9 — DataLoaders
# ─────────────────────────────────────────────
def build_dataloaders(train_df, val_df, test_df):
    train_transform, eval_transform = get_transforms()

    train_loader = DataLoader(
        MVSADataset(train_df, train_transform),
        batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(
        MVSADataset(val_df,   eval_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(
        MVSADataset(test_df,  eval_transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    print(f"[Step 9] Batches — Train:{len(train_loader)} | Val:{len(val_loader)} | Test:{len(test_loader)}")
    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def preprocess():
    df                          = load_labels(LABEL_FILE)
    df                          = resolve_paths(df, DATA_DIR)
    df                          = load_and_clean_texts(df)
    df                          = encode_labels(df)
    train_df, val_df, test_df   = split_data(df)
    save_splits(train_df, val_df, test_df)
    train_loader, val_loader, test_loader = build_dataloaders(train_df, val_df, test_df)
    print("\n✅ Preprocessing complete — dataloaders ready for training.")
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    preprocess()
