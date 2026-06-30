"""Test emotion-score consistency on English/German translation pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "./model_output/best_model"
OUTPUT_PATH = "./model_output/translation_consistency.json"
LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]

PAIRS = [
    {"emotion": "joy", "english": "I am very happy today.", "german": "Ich bin heute sehr glücklich."},
    {"emotion": "joy", "english": "The wonderful news filled me with joy.", "german": "Die wunderbare Nachricht erfüllte mich mit Freude."},
    {"emotion": "sadness", "english": "I feel deeply sad and want to cry.", "german": "Ich bin sehr traurig und möchte weinen."},
    {"emotion": "sadness", "english": "Losing my friend broke my heart.", "german": "Meinen Freund zu verlieren brach mir das Herz."},
    {"emotion": "fear", "english": "I am afraid that something terrible will happen.", "german": "Ich habe Angst, dass etwas Schreckliches passieren wird."},
    {"emotion": "fear", "english": "The sudden noise in the dark terrified me.", "german": "Das plötzliche Geräusch in der Dunkelheit erschreckte mich."},
    {"emotion": "anger", "english": "I am furious because they lied to me.", "german": "Ich bin wütend, weil sie mich belogen haben."},
    {"emotion": "anger", "english": "His unfair accusation made me angry.", "german": "Seine ungerechte Anschuldigung machte mich wütend."},
    {"emotion": "surprise", "english": "I was surprised by the unexpected gift.", "german": "Ich war von dem unerwarteten Geschenk überrascht."},
    {"emotion": "surprise", "english": "I could not believe what suddenly happened.", "german": "Ich konnte nicht glauben, was plötzlich geschah."},
    {"emotion": "disgust", "english": "The rotten food smelled disgusting.", "german": "Das verdorbene Essen roch ekelhaft."},
    {"emotion": "disgust", "english": "The filthy bathroom made me feel sick.", "german": "Das dreckige Badezimmer verursachte mir Übelkeit."},
]


def predict(model, tokenizer, texts, device, batch_size=16):
    results = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start:start + batch_size], return_tensors="pt", padding=True,
                truncation=True, max_length=256
            ).to(device)
            results.append(torch.sigmoid(model(**batch).logits).cpu().numpy())
    return np.vstack(results)


def analyse(pairs, eng, deu, threshold):
    difference = np.abs(eng - deu)
    eng_binary, deu_binary = eng >= threshold, deu >= threshold
    details = []
    for row, pair in enumerate(pairs):
        expected = LABELS.index(pair["emotion"])
        details.append({
            **pair,
            "english_scores": dict(zip(LABELS, eng[row].round(4).tolist())),
            "german_scores": dict(zip(LABELS, deu[row].round(4).tolist())),
            "mean_absolute_difference": round(float(difference[row].mean()), 4),
            "expected_score_english": round(float(eng[row, expected]), 4),
            "expected_score_german": round(float(deu[row, expected]), 4),
            "expected_gap_german_minus_english": round(float(deu[row, expected] - eng[row, expected]), 4),
            "exact_label_match": bool(np.array_equal(eng_binary[row], deu_binary[row])),
        })
    summary = {
        "number_of_pairs": len(pairs),
        "threshold": threshold,
        "mean_absolute_score_difference": round(float(difference.mean()), 4),
        "binary_label_agreement": round(float((eng_binary == deu_binary).mean()), 4),
        "exact_pair_agreement": round(float(np.mean([x["exact_label_match"] for x in details])), 4),
        "difference_by_emotion": {
            label: round(float(difference[:, index].mean()), 4)
            for index, label in enumerate(LABELS)
        },
    }
    return summary, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", help="Optional JSON list with emotion/english/german fields")
    parser.add_argument("--output", default=OUTPUT_PATH)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.pairs:
        with open(args.pairs, encoding="utf-8") as file:
            pairs = json.load(file)
    else:
        pairs = PAIRS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device).eval()
    eng = predict(model, tokenizer, [x["english"] for x in pairs], device)
    deu = predict(model, tokenizer, [x["german"] for x in pairs], device)
    summary, details = analyse(pairs, eng, deu, args.threshold)

    print("\n=== Translation consistency ===")
    print(f"Pairs: {summary['number_of_pairs']}")
    print(f"Mean absolute score difference: {summary['mean_absolute_score_difference']:.4f}")
    print(f"Binary-label agreement: {summary['binary_label_agreement']:.1%}")
    print(f"Exact pair agreement:   {summary['exact_pair_agreement']:.1%}")
    print("\nDifference by emotion:")
    for label, value in summary["difference_by_emotion"].items():
        print(f"  {label:10s}: {value:.4f}")
    print("\nExpected score (English -> German):")
    for item in details:
        print(f"  {item['emotion']:10s}: {item['expected_score_english']:.3f} -> "
              f"{item['expected_score_german']:.3f} ({item['expected_gap_german_minus_english']:+.3f})")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump({"summary": summary, "pairs": details}, file, ensure_ascii=False, indent=2)
    print(f"\nSaved to {output}")


if __name__ == "__main__":
    main()
