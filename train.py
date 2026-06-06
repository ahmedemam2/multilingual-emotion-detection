# Klassen im Datensatz:
# joy       :  979 / 4293 (22.8%)
# sadness   : 1128 / 4293 (26.3%)
# fear      : 1499 / 4293 (34.9%)
# anger     :  885 / 4293 (20.6%)
# surprise  :  768 / 4293 (17.9%)
# disgust   :  668 / 4293 (15.6%)

import json
import numpy as np
from tokenizer import apply_tokenization, load_splits
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import f1_score, matthews_corrcoef

# ── KI-Steckbrief (copied this from Fruanhofer like a copycat)
# Modell: xlm-roberta-base
# Aufgabe: Multi-Label Emotion Classification (SemEval-2025 Task 11)
# Sprachen: Englisch, Deutsch (cross-lingual transfer)
# Trainingsdaten: BRIGHTER-emotion-categories (~5.300 Beispiele)
# Leistung: Macro-F1 (offizielle Metrik), Macro-MCC (Robustheit bei Imbalance)
# Limitationen: 
#   - Nicht für Echtzeit-Anwendungen optimiert
#   - Kann bei sehr kurzen Texten (<5 Wörter) unzuverlässig sein
# ─────────────────────────────────────────────────────────────────────

MODEL_NAME = "xlm-roberta-base"
OUTPUT_DIR = "./model_output"
NUM_LABELS = 6
BATCH_SIZE = 2                      # Nur 2 Beispiele gleichzeitig im Speicher
GRADIENT_ACCUMULATION = 8           # Simuliert eine effektive Batch-Size von 16 (2 * 8)
EPOCHS = 5
LEARNING_RATE = 2e-5
THRESHOLD = 0.5
EMOTION_LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]
 
def load_model():
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification"
    )
    return model

# Metriken berechnen (F1 UND MCC) 
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    
    # Sigmoids
    probs = 1 / (1 + np.exp(-logits))    
    # 0.5 Schwellwert
    predictions = (probs >= THRESHOLD).astype(int)
    labels = labels.astype(int)

    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    # MCC, da die Klassen unausgeglichen sind. MCC gibt einen Wert zwischen -1 und 1 zurück, wobei 1 perfekt, 0 zufällig und -1 komplett falsch ist.
    mcc_scores = []
    per_label_results = {}
    
    for i, label_name in enumerate(EMOTION_LABELS):
        # F1 pro Label
        f1 = f1_score(labels[:, i], predictions[:, i], zero_division=0)
        per_label_results[f"f1_{label_name}"] = f1
        
        # MCC pro Label
        mcc = matthews_corrcoef(labels[:, i], predictions[:, i]) 
        mcc_scores.append(mcc)
        per_label_results[f"mcc_{label_name}"] = mcc

    macro_mcc = np.mean(mcc_scores)

    result = {
        "macro_f1": macro_f1,
        "macro_mcc": macro_mcc
    }
    result.update(per_label_results) 
    
    return result

def train(train_ds, val_ds, model):
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,       
        per_device_eval_batch_size=BATCH_SIZE * 2,    # Evaluation kann etwas größer sein
        gradient_accumulation_steps=GRADIENT_ACCUMULATION, 
        learning_rate=LEARNING_RATE,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",             
        greater_is_better=True,                      
        fp16=True,                 # doppelte Geschwindigkeit
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    return trainer

# MAin
if __name__ == "__main__":
    print("Lade und tokenisiere Daten...")
    hf_train, hf_val, hf_test = load_splits()
    train_ds, val_ds, test_ds = apply_tokenization(hf_train, hf_val, hf_test)
    print("Lade Modell...")
    model = load_model()
    print("Starte Training...")
    trainer = train(train_ds, val_ds, model)
    print("Speichere bestes Modell...")
    trainer.save_model(f"{OUTPUT_DIR}/best_model")
    print("\nFinale Evaluation auf Val-Set:")
    results = trainer.evaluate(val_ds)
    # Nach der Evaluation
    print("\n--- Finale Ergebnisse ---")
    final_results = {}
    for key, val in results.items():
        if "mcc" in key or "f1" in key:
            print(f"  {key}: {val:.4f}")
            final_results[key] = round(val, 4)
    with open(f"{OUTPUT_DIR}/eval_results.json", "w") as f:
        json.dump(final_results, f, indent=2)

    print(f"\n Ergebnisse gespeichert in {OUTPUT_DIR}/eval_results.json")