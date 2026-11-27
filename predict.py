
import json
import pickle
from pathlib import Path

import torch
import torch.nn as nn


MODEL_DIR = Path("model")


# Same neural network architecture as in train.py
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


def load_model():
    config_path = MODEL_DIR / "config.json"
    vectorizer_path = MODEL_DIR / "vectorizer.pkl"
    weights_path = MODEL_DIR / "model.pt"

    for path in [config_path, vectorizer_path, weights_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: {path}. Run python train.py first."
            )

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    with open(vectorizer_path, "rb") as file:
        vectorizer = pickle.load(file)

    model = SentimentNN(
        input_dim=config["input_dim"],
        num_classes=config["num_classes"],
    )

    model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    model.eval()

    return model, vectorizer, config


def predict_sentiment(text, model, vectorizer, config):
    features = vectorizer.transform([text]).toarray()
    features = torch.tensor(features, dtype=torch.float32)

    with torch.no_grad():
        logits = model(features)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_index = int(torch.argmax(probabilities).item())

    predicted_label = config["classes"][predicted_index]
    confidence = float(probabilities[predicted_index].item())

    return predicted_label, confidence


def main():
    model, vectorizer, config = load_model()

    print("IMDB Sentiment Analysis")
    print("Type a movie review to analyze it.")
    print("Type 'quit' to exit.\n")

    while True:
        review = input("Your review: ").strip()

        if review.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        if not review:
            print("Please enter a review.\n")
            continue

        label, confidence = predict_sentiment(
            review, model, vectorizer, config
        )

        print(f"Predicted sentiment: {label}")
        print(f"Model confidence: {confidence:.2%}\n")


if __name__ == "__main__":
    main()
