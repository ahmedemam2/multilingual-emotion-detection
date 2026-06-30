"""SHAP experiment for English/German emotion-classification pairs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_PATH = "./model_output/best_model"
PAIR_PATH = "./translation_pairs_180.json"
OUTPUT_DIR = "./model_output/shap_experiment"

LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", default=PAIR_PATH)
    parser.add_argument("--pairs-per-emotion", type=int, default=2)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    return parser.parse_args()


def load_pairs(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def stratified_sample(pairs, n, seed):
    rng = np.random.default_rng(seed)
    selected = []

    for emotion in LABELS:
        candidates = [p for p in pairs if p["emotion"] == emotion]
        indices = rng.choice(len(candidates), size=n, replace=False)
        selected.extend(candidates[i] for i in indices)

    return selected


def make_predict_function(model, tokenizer, device):
    def predict_proba(texts):
        inputs = tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        with torch.inference_mode():
            logits = model(**inputs).logits

        return torch.sigmoid(logits).cpu().numpy()

    return predict_proba


def clean_tokens(tokens, values):
    """
    Clean SHAP tokenizer output.

    Important:
    We do NOT merge everything into one long string.
    Each visible word/subword remains separately readable.
    """
    cleaned = []

    for token, value in zip(tokens, values):
        token = str(token)

        token = token.replace("▁", "").strip()

        if token in {"", "<s>", "</s>", "<pad>"}:
            continue

        if not any(ch.isalnum() for ch in token):
            continue

        cleaned.append((token, float(value)))

    return cleaned


def explain_text(explainer, predict_proba, text, emotion, top_n):
    emotion_index = LABELS.index(emotion)

    explanation = explainer([text])
    tokens = explanation.data[0]
    values = np.asarray(explanation.values[0])[:, emotion_index]

    cleaned = clean_tokens(tokens, values)
    ranked = sorted(cleaned, key=lambda x: abs(x[1]), reverse=True)

    probability = float(predict_proba([text])[0, emotion_index])

    return {
        "text": text,
        "probability": probability,
        "tokens": [
            {"token": token, "shap_value": value}
            for token, value in cleaned
        ],
        "top_contributions": [
            {"token": token, "shap_value": value}
            for token, value in ranked[:top_n]
        ],
    }


def save_single_plot(result, emotion, language, pair_number, path):
    contributions = result["top_contributions"]

    tokens = [x["token"] for x in contributions][::-1]
    values = [x["shap_value"] for x in contributions][::-1]

    colors = ["red" if v > 0 else "blue" for v in values]

    plt.figure(figsize=(10, 5))
    plt.barh(tokens, values, color=colors)
    plt.axvline(0, color="black", linestyle="--", linewidth=1)

    plt.xlabel("SHAP value")
    plt.title(
        f"{emotion.capitalize()} | {language} | Pair {pair_number} | "
        f"Score: {result['probability']:.3f}"
    )

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_comparison_plot(english_result, german_result, emotion, pair_number, path):
    english = english_result["top_contributions"]
    german = german_result["top_contributions"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharex=False)

    for ax, result, title in [
        (axes[0], english_result, "English"),
        (axes[1], german_result, "German"),
    ]:
        contributions = result["top_contributions"]
        tokens = [x["token"] for x in contributions][::-1]
        values = [x["shap_value"] for x in contributions][::-1]
        colors = ["red" if v > 0 else "blue" for v in values]

        ax.barh(tokens, values, color=colors)
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{title} | Score: {result['probability']:.3f}")
        ax.set_xlabel("SHAP value")

    fig.suptitle(f"{emotion.capitalize()} | Pair {pair_number}", fontsize=16)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def aggregate(records):
    summary = {}

    for emotion in LABELS:
        emotion_records = [r for r in records if r["emotion"] == emotion]

        english_scores = [r["english"]["probability"] for r in emotion_records]
        german_scores = [r["german"]["probability"] for r in emotion_records]

        summary[emotion] = {
            "mean_english_score": float(np.mean(english_scores)),
            "mean_german_score": float(np.mean(german_scores)),
            "mean_gap_german_minus_english": float(
                np.mean(np.array(german_scores) - np.array(english_scores))
            ),
        }

    return summary


def save_summary_barplot(summary, output_dir):
    emotions = LABELS
    english_scores = [summary[e]["mean_english_score"] for e in emotions]
    german_scores = [summary[e]["mean_german_score"] for e in emotions]

    x = np.arange(len(emotions))
    width = 0.35

    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, english_scores, width, label="English")
    plt.bar(x + width / 2, german_scores, width, label="German")

    plt.xticks(x, emotions)
    plt.ylabel("Mean expected emotion score")
    plt.title("Mean expected emotion score by language")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "summary_language_scores.png", dpi=180)
    plt.close()


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    single_dir = output_dir / "single_plots"
    comparison_dir = output_dir / "comparison_plots"

    single_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)

    pairs = stratified_sample(
        load_pairs(args.pairs),
        args.pairs_per_emotion,
        args.seed,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Selected pairs: {len(pairs)}")

    tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()

    predict_proba = make_predict_function(model, tokenizer, device)
    explainer = shap.Explainer(predict_proba, tokenizer, output_names=LABELS)

    records = []
    counters = {emotion: 0 for emotion in LABELS}

    for i, pair in enumerate(pairs, start=1):
        emotion = pair["emotion"]
        counters[emotion] += 1
        pair_number = counters[emotion]

        print(f"[{i}/{len(pairs)}] {emotion} pair {pair_number}")

        english_result = explain_text(
            explainer,
            predict_proba,
            pair["english"],
            emotion,
            args.top_n,
        )

        german_result = explain_text(
            explainer,
            predict_proba,
            pair["german"],
            emotion,
            args.top_n,
        )

        save_single_plot(
            english_result,
            emotion,
            "English",
            pair_number,
            single_dir / f"{emotion}_pair_{pair_number:02d}_english.png",
        )

        save_single_plot(
            german_result,
            emotion,
            "German",
            pair_number,
            single_dir / f"{emotion}_pair_{pair_number:02d}_german.png",
        )

        save_comparison_plot(
            english_result,
            german_result,
            emotion,
            pair_number,
            comparison_dir / f"{emotion}_pair_{pair_number:02d}_comparison.png",
        )

        records.append({
            "emotion": emotion,
            "pair_number": pair_number,
            "english_text": pair["english"],
            "german_text": pair["german"],
            "english": english_result,
            "german": german_result,
            "score_gap_german_minus_english": german_result["probability"] - english_result["probability"],
        })

    summary = aggregate(records)
    save_summary_barplot(summary, output_dir)

    with open(output_dir / "shap_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "pairs": records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nDone. Results saved to: {output_dir}")
    print(f"Comparison plots saved to: {comparison_dir}")


if __name__ == "__main__":
    main()