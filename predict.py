import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH     = "./model_output/best_model"
EMOTION_LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]
THRESHOLD      = 0.5

tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    probs       = torch.sigmoid(logits).squeeze().numpy()
    predictions = (probs >= THRESHOLD).astype(int)

    print(f"\nText: {text}\n")
    print("Erkannte Emotionen:")
    for label, prob, pred in zip(EMOTION_LABELS, probs, predictions):
        print(f"  {label:10s}: {prob:.2f}")

if __name__ == "__main__":
    predict("Heute war ein schrecklicher Tag. Ein Kollege hat mich vor allen unfair beschuldigt. Ich bin wütend, weil ich nichts falsch gemacht habe, und gleichzeitig traurig, weil mich sein Verhalten sehr verletzt hat.")