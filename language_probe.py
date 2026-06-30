import os

print("Datei:", __file__)
print("Ordner:", os.getcwd())
print("Starte Language Probe...")
from datasets import load_from_disk

print("1")
import torch
print("2")

import numpy as np
print("3")

from sklearn.linear_model import LogisticRegression
print("4")

from sklearn.model_selection import train_test_split
print("5")

from transformers import AutoModel, AutoTokenizer
print("6")

print("7")

MODEL_PATH = "./model_output/best_model"
tokenizer  = AutoTokenizer.from_pretrained("xlm-roberta-base")
# model      = AutoModel.from_pretrained(MODEL_PATH)  # nur Backbone, ohne Emotion-Kopf
print("Lade Modell...")
model = AutoModel.from_pretrained(MODEL_PATH)
print("Modell geladen.")
model.eval()

def get_embeddings(texts, device):
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            batch = texts[i:i+16]
            inputs = tokenizer(batch, return_tensors="pt", padding=True,
                                truncation=True, max_length=256).to(device)
            outputs = model(**inputs)
            # [CLS]-Token Repräsentation = der "Zusammenfassungs-Vektor"
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls_embeddings)
    return np.vstack(embeddings)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Verwende Gerät: {device}")
    test_raw = load_from_disk("./cached_datasets/test_set").to_pandas()

    texts     = test_raw["text"].tolist()
    languages = test_raw["language"].tolist()  # "eng" oder "deu"

    print("Berechne Embeddings...")
    X = get_embeddings(texts, device)
    y = [1 if lang == "deu" else 0 for lang in languages]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    probe = LogisticRegression(max_iter=1000)
    probe.fit(X_train, y_train)

    accuracy = probe.score(X_test, y_test)
    print(f"\nLanguage Probe Genauigkeit: {accuracy:.3f}")
    print(f"(50% = Zufall, kein Sprachsignal | 95%+ = starkes Sprachsignal im Embedding)") 
    #Das Modell kann die Sprachen gut erkennen, aber das sagt nichts 
    #darüber aus, ob Emotionen unterschiedlich behandelt werden. Wir
    #müssendenselben Inhalt bewerten (Satzpaar), um zu sehen, ob die
    #Emotionen unterschiedlich behandelt werden. (Kontrolliert)