"""SHAP experiment for English/German emotion-classification pairs.

The experiment selects the same number of translation pairs for every emotion,
explains the expected emotion in both languages and saves unique plots plus an
aggregate JSON report. No LIME code is used.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import shap
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_PATH = "./model_output/best_model"
PAIR_PATH = "./translation_pairs_180.json"
OUTPUT_DIR = "./model_output/shap_experiment"
LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default=PAIR_PATH, help="JSON file containing translation pairs")
    parser.add_argument("--pairs-per-emotion", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    return parser.parse_args()


def load_pairs(path):
    with open(path, encoding="utf-8") as file:
        pairs = json.load(file)
    required = {"emotion", "english", "german"}
    for index, pair in enumerate(pairs):
        missing = required - set(pair)
        if missing:
            raise ValueError(f"Pair {index} is missing fields: {sorted(missing)}")
        if pair["emotion"] not in LABELS:
            raise ValueError(f"Unknown emotion in pair {index}: {pair['emotion']}")
    return pairs


def stratified_sample(pairs, number, seed):
    """Select a reproducible random sample for every emotion."""
    rng = np.random.default_rng(seed)
    selected = []
    for emotion in LABELS:
        candidates = [pair for pair in pairs if pair["emotion"] == emotion]
        if len(candidates) < number:
            raise ValueError(f"Only {len(candidates)} pairs available for {emotion}")
        indices = rng.choice(len(candidates), size=number, replace=False)
        selected.extend(candidates[index] for index in sorted(indices))
    return selected


def make_predict_function(model, tokenizer, device):
    def predict_proba(texts):
        inputs = tokenizer(
            list(texts), return_tensors="pt", padding=True, truncation=True,
            max_length=256
        ).to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits
        return torch.sigmoid(logits).cpu().numpy()
    return predict_proba


def merge_subwords(tokens, values):
    """Merge XLM-R SentencePiece fragments and add their SHAP values."""
    merged = []
    for raw_token, raw_value in zip(tokens, values):
        token = str(raw_token)
        if token in {"<s>", "</s>", "<pad>"} or not token.strip():
            continue
        starts_word = token.startswith("▁") or token.startswith(" ")
        piece = token.replace("▁", " ").strip()
        # Punctuation is omitted so the report focuses on readable words.
        if not any(character.isalnum() for character in piece):
            continue
        if starts_word or not merged:
            merged.append([piece, float(raw_value)])
        else:
            merged[-1][0] += piece
            merged[-1][1] += float(raw_value)
    return [(token, value) for token, value in merged]


def explain_text(explainer, predict_proba, text, emotion, top_n):
    emotion_index = LABELS.index(emotion)
    explanation = explainer([text])
    tokens = explanation.data[0]
    values = np.asarray(explanation.values[0])[:, emotion_index]
    usable = merge_subwords(tokens, values)
    ranked = sorted(usable, key=lambda item: abs(item[1]), reverse=True)
    probability = float(predict_proba([text])[0, emotion_index])
    return {
        "probability": probability,
        "mean_absolute_shap": float(np.mean([abs(value) for _, value in usable])),
        "positive_shap_sum": float(sum(max(value, 0) for _, value in usable)),
        "negative_shap_sum": float(sum(min(value, 0) for _, value in usable)),
        "top_contributions": [
            {"token": token, "shap_value": value}
            for token, value in ranked[:top_n]
        ],
    }


def save_contribution_plot(result, emotion, language, pair_number, path):
    contributions = result["top_contributions"]
    tokens = [item["token"] for item in contributions][::-1]
    values = [item["shap_value"] for item in contributions][::-1]
    colors = ["#d73027" if value > 0 else "#4575b4" for value in values]

    plt.figure(figsize=(9, 5))
    plt.barh(tokens, values, color=colors)
    plt.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("SHAP-Wert (Beitrag zum Emotions-Score)")
    plt.title(
        f"{emotion.capitalize()} | {language} | Paar {pair_number} | "
        f"Score: {result['probability']:.3f}"
    )
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def aggregate(records):
    summary = {}
    for emotion in LABELS:
        emotion_records = [record for record in records if record["emotion"] == emotion]
        summary[emotion] = {}
        for language in ("english", "german"):
            values = [record[language] for record in emotion_records]
            summary[emotion][language] = {
                "mean_target_probability": float(np.mean([value["probability"] for value in values])),
                "mean_absolute_shap": float(np.mean([value["mean_absolute_shap"] for value in values])),
            }
        summary[emotion]["probability_gap_german_minus_english"] = float(np.mean([
            record["german"]["probability"] - record["english"]["probability"]
            for record in emotion_records
        ]))
    return summary


def save_summary_heatmaps(summary, output_dir):
    probability_matrix = np.array([
        [summary[emotion][language]["mean_target_probability"] for emotion in LABELS]
        for language in ("english", "german")
    ])
    importance_matrix = np.array([
        [summary[emotion][language]["mean_absolute_shap"] for emotion in LABELS]
        for language in ("english", "german")
    ])

    for matrix, filename, title, fmt, cmap in [
        (probability_matrix, "target_probability_heatmap.png",
         "Mittlerer Score der erwarteten Emotion", ".3f", "YlGnBu"),
        (importance_matrix, "mean_absolute_shap_heatmap.png",
         "Mittlere absolute SHAP-Beiträge pro Token", ".4f", "YlOrRd"),
    ]:
        plt.figure(figsize=(10, 3.5))
        sns.heatmap(
            matrix, annot=True, fmt=fmt, cmap=cmap,
            xticklabels=LABELS, yticklabels=["Englisch", "Deutsch"],
            linewidths=0.5
        )
        plt.xlabel("Erwartete Emotion")
        plt.ylabel("Sprache")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=180)
        plt.close()


def save_report_text(summary, pair_count, output_dir):
    largest_gap_emotion = max(
        LABELS, key=lambda emotion: abs(summary[emotion]["probability_gap_german_minus_english"])
    )
    largest_gap = summary[largest_gap_emotion]["probability_gap_german_minus_english"]
    direction = "höher" if largest_gap > 0 else "niedriger"
    text = (
        "SHAP-Experiment – Berichtstext\n\n"
        f"Für die qualitative Erklärungsanalyse wurden {pair_count} semantisch "
        "äquivalente englisch-deutsche Übersetzungspaare untersucht. Für jede der "
        "sechs Emotionen wurde dieselbe Anzahl an Paaren mit einem festen Zufallsseed "
        "ausgewählt. SHAP schätzt für jedes Token, wie stark es den Score der erwarteten "
        "Emotion erhöht oder senkt. Positive SHAP-Werte erhöhen und negative SHAP-Werte "
        "reduzieren den jeweiligen Emotions-Score.\n\n"
        f"Der größte mittlere sprachliche Score-Unterschied trat bei {largest_gap_emotion} "
        f"auf. Der deutsche Score war dabei durchschnittlich {abs(largest_gap):.3f} "
        f"Punkte {direction} als der englische Score. Die Einzelplots zeigen zusätzlich, "
        "welche Wörter diesen Unterschied in konkreten Beispielen beeinflussen. Die "
        "SHAP-Ergebnisse sind als lokale, qualitative Erklärungen zu interpretieren. "
        "Sie ergänzen den Übersetzungskonsistenz-Test, beweisen allein jedoch keine "
        "allgemeine sprachliche Verzerrung des Modells.\n"
    )
    (output_dir / "report_text_de.txt").write_text(text, encoding="utf-8")


def main():
    args = parse_args()
    if args.pairs_per_emotion < 1:
        raise ValueError("--pairs-per-emotion must be at least 1")

    output_dir = Path(args.output_dir)
    plot_dir = output_dir / "individual_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    pairs = stratified_sample(load_pairs(args.pairs), args.pairs_per_emotion, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Selected pairs: {len(pairs)} ({args.pairs_per_emotion} per emotion)")
    print("Loading model and SHAP explainer...")
    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device).eval()
    predict_proba = make_predict_function(model, tokenizer, device)
    explainer = shap.Explainer(predict_proba, tokenizer, output_names=LABELS)

    records = []
    emotion_counters = {emotion: 0 for emotion in LABELS}
    for overall_index, pair in enumerate(pairs, start=1):
        emotion = pair["emotion"]
        emotion_counters[emotion] += 1
        pair_number = emotion_counters[emotion]
        print(f"[{overall_index}/{len(pairs)}] Explaining {emotion} pair {pair_number}...")
        record = {"emotion": emotion, "pair_number": pair_number}
        for language in ("english", "german"):
            text = pair[language]
            result = explain_text(explainer, predict_proba, text, emotion, args.top_n)
            result["text"] = text
            record[language] = result
            filename = f"{emotion}_pair_{pair_number:02d}_{language}.png"
            save_contribution_plot(
                result, emotion, language.capitalize(), pair_number, plot_dir / filename
            )
        records.append(record)

    summary = aggregate(records)
    save_summary_heatmaps(summary, output_dir)
    save_report_text(summary, len(pairs), output_dir)
    with (output_dir / "shap_results.json").open("w", encoding="utf-8") as file:
        json.dump(
            {"configuration": vars(args), "summary": summary, "pairs": records},
            file, ensure_ascii=False, indent=2
        )

    print(f"\nExperiment complete. Results saved to: {output_dir}")
    print("Report text: report_text_de.txt")


if __name__ == "__main__":
    main()
