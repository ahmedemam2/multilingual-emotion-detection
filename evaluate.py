import json
import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import f1_score, matthews_corrcoef
from tokenizer import apply_tokenization, load_splits

MODEL_PATH     = "./model_output/best_model"
SAVE_PATH      = "./cached_datasets"
OUTPUT_DIR     = "./model_output"
THRESHOLD      = 0.5
EMOTION_LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]

def predict(model, dataset, device):
    model.eval()
    all_logits = []
    all_labels = []

    loader = torch.utils.data.DataLoader(dataset, batch_size=16)

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(outputs.logits.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.vstack(all_logits), np.vstack(all_labels)

def evaluate_split(model, dataset, device, split_name):
    logits, labels = predict(model, dataset, device)
    probs       = 1 / (1 + np.exp(-logits))
    predictions = (probs >= THRESHOLD).astype(int)
    labels      = labels.astype(int)

    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    results  = {"split": split_name, "macro_f1": macro_f1}

    print(f"\n── {split_name} ──")
    print(f"  Macro-F1: {macro_f1:.4f}")

    for i, label in enumerate(EMOTION_LABELS):
        f1  = f1_score(labels[:, i], predictions[:, i], zero_division=0)
        mcc = matthews_corrcoef(labels[:, i], predictions[:, i])
        results[f"f1_{label}"]  = round(f1,  4)
        results[f"mcc_{label}"] = round(mcc, 4)
        print(f"  {label:10s} → F1: {f1:.4f}  MCC: {mcc:.4f}")

    return results

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Modell laden
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)

    # Daten laden und tokenisieren
    hf_train, hf_val, hf_test = load_splits()
    _, _, test_ds = apply_tokenization(hf_train, hf_val, hf_test)

    # Gesamtes Test-Set
    all_results = []
    all_results.append(evaluate_split(model, test_ds, device, "test_all"))

    # Englisch vs. Deutsch getrennt
    hf_test_raw = load_from_disk(f"{SAVE_PATH}/test_set")

    for lang in ["eng", "deu"]:
        indices = [i for i, x in enumerate(hf_test_raw["language"]) if x == lang]
        lang_ds = test_ds.select(indices)
        all_results.append(evaluate_split(model, lang_ds, device, f"test_{lang}"))

    # Speichern
    with open(f"{OUTPUT_DIR}/test_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n Ergebnisse gespeichert in {OUTPUT_DIR}/test_results.json")