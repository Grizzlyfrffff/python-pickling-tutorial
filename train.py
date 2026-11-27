
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset


# Configuration
DATA_PATH = Path("imdb-sentiment-nn/data/imdb_top_500.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 10
BATCH_SIZE = 32
MAX_FEATURES = 10000

torch.manual_seed(SEED)
np.random.seed(SEED)


# Neural network
class SentimentNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def main():
    # 1. Load dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Put imdb_top_500.csv inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # 2. Detect text and label columns
    text_candidates = ["review", "text", "content", "review_text"]
    label_candidates = ["sentiment", "label", "target", "polarity"]

    text_col = next(
        (c for c in text_candidates if c in df.columns), None
    )
    label_col = next(
        (c for c in label_candidates if c in df.columns), None
    )

    if text_col is None or label_col is None:
        raise ValueError(
            "Could not identify the text and sentiment columns. "
            f"Available columns: {df.columns.tolist()}"
        )

    # 3. Clean data
    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].astype(str)
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()

    # Normalize common sentiment labels
    label_mapping = {
        "negative": "negative",
        "neg": "negative",
        "0": "negative",
        "positive": "positive",
        "pos": "positive",
        "1": "positive",
    }
    df[label_col] = df[label_col].map(
        lambda value: label_mapping.get(value, value)
    )

    if df[label_col].nunique() != 2:
        raise ValueError(
            f"Expected 2 sentiment classes, found: "
            f"{df[label_col].unique().tolist()}"
        )

    X = df[text_col].tolist()
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[label_col])

    # 4. Split training and test data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y,
    )

    # 5. Convert text into numerical TF-IDF features
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )

    X_train_vec = vectorizer.fit_transform(X_train).toarray()
    X_test_vec = vectorizer.transform(X_test).toarray()

    X_train_tensor = torch.tensor(X_train_vec, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test_vec, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # 6. Train neural network
    model = SentimentNN(
        input_dim=X_train_tensor.shape[1],
        num_classes=len(encoder.classes_),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {total_loss / len(loader):.4f}"
        )

    # 7. Evaluate on test data
    model.eval()
    with torch.no_grad():
        predictions = model(X_test_tensor).argmax(dim=1).numpy()

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test F1 score: {f1:.4f}")

    # 8. Save model, vectorizer, configuration and metrics
    torch.save(model.state_dict(), MODEL_DIR / "model.pt")

    with open(MODEL_DIR / "vectorizer.pkl", "wb") as file:
        pickle.dump(vectorizer, file)

    config = {
        "input_dim": int(X_train_tensor.shape[1]),
        "hidden_dims": [128, 64],
        "num_classes": int(len(encoder.classes_)),
        "classes": encoder.classes_.tolist(),
        "text_column": text_col,
        "label_column": label_col,
    }

    with open(MODEL_DIR / "config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    metrics = {
        "accuracy": float(accuracy),
        "f1_score": float(f1),
        "epochs": EPOCHS,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
    }

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\nTraining complete!")
    print("Saved files:")
    for path in sorted(MODEL_DIR.iterdir()):
        print(f" - {path}")


if __name__ == "__main__":
    main()
