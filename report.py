import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

OUTPUT_DIR     = "./model_output"
EMOTION_LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]
os.makedirs(f"{OUTPUT_DIR}/plots", exist_ok=True)

def load_results():
    with open(f"{OUTPUT_DIR}/test_results.json") as f:
        return json.load(f)

def plot_per_label_f1(results):
    # F1 pro Emotion für alle Splits
    splits = {r["split"]: r for r in results}

    x     = np.arange(len(EMOTION_LABELS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (split, color) in enumerate([
        ("test_all", "steelblue"),
        ("test_eng", "seagreen"),
        ("test_deu", "coral")
    ]):
        f1_scores = [splits[split][f"f1_{l}"] for l in EMOTION_LABELS]
        ax.bar(x + i * width, f1_scores, width, label=split, color=color)

    ax.set_xlabel("Emotion")
    ax.set_ylabel("F1-Score")
    ax.set_title("Per-Label F1 — Englisch vs. Deutsch vs. Gesamt")
    ax.set_xticks(x + width)
    ax.set_xticklabels(EMOTION_LABELS)
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/plots/per_label_f1.png", dpi=150)
    print("✅ Plot gespeichert: per_label_f1.png")

def plot_macro_f1_comparison(results):
    splits     = [r["split"] for r in results]
    macro_f1s  = [r["macro_f1"] for r in results]
    colors     = ["steelblue", "seagreen", "coral"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(splits, macro_f1s, color=colors)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Macro-F1 Vergleich: Gesamt vs. Englisch vs. Deutsch")
    ax.set_ylim(0, 1)

    for bar, val in zip(bars, macro_f1s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=11)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/plots/macro_f1_comparison.png", dpi=150)
    print("✅ Plot gespeichert: macro_f1_comparison.png")

if __name__ == "__main__":
    results = load_results()
    plot_per_label_f1(results)
    plot_macro_f1_comparison(results)
    print("\n Alle Plots gespeichert in model_output/plots/")