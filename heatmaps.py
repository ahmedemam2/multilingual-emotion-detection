"""Erstellt Heatmaps aus den vorhandenen Test- und Übersetzungsergebnissen."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


OUTPUT_DIR = "./model_output"
PLOT_DIR = f"{OUTPUT_DIR}/plots"
EMOTIONS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]
SPLITS = ["test_all", "test_eng", "test_deu"]
SPLIT_NAMES = ["Gesamt", "Englisch", "Deutsch"]


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def metric_heatmap(results, metric, filename, title):
    """Erstellt eine F1- oder MCC-Heatmap."""
    result_map = {result["split"]: result for result in results}
    matrix = np.array([
        [result_map[split][f"{metric}_{emotion}"] for emotion in EMOTIONS]
        for split in SPLITS
    ])

    plt.figure(figsize=(10, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=-1 if metric == "mcc" else 0,
        vmax=1,
        xticklabels=EMOTIONS,
        yticklabels=SPLIT_NAMES,
        linewidths=0.5,
    )
    plt.xlabel("Emotion")
    plt.ylabel("Test-Split")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{filename}", dpi=180)
    plt.close()
    print(f"Gespeichert: {PLOT_DIR}/{filename}")


def translation_heatmap(data):
    """Erstellt eine Heatmap der Abweichungen zwischen Übersetzungspaaren."""
    summary = data["summary"]
    differences = summary["difference_by_emotion"]
    matrix = np.array([[differences[emotion] for emotion in EMOTIONS]])

    mean_difference = summary.get(
        "mean_absolute_score_difference",
        summary.get("overall_mean_absolute_score_difference"),
    )
    exact_agreement = summary.get(
        "exact_pair_agreement",
        summary.get("exact_pair_label_agreement"),
    )

    plt.figure(figsize=(11, 3))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        vmin=0,
        vmax=max(0.4, float(matrix.max())),
        xticklabels=EMOTIONS,
        yticklabels=["Score-Differenz"],
        linewidths=0.5,
    )
    plt.xlabel("Emotion")
    plt.ylabel("")
    plt.title(
        f"Übersetzungskonsistenz ({summary['number_of_pairs']} Paare)\n"
        f"Mittlere Differenz: {mean_difference:.3f} | "
        f"Label-Übereinstimmung: {summary['binary_label_agreement']:.1%} | "
        f"Exakte Paare: {exact_agreement:.1%}"
    )
    plt.tight_layout()
    filename = "translation_consistency_heatmap.png"
    plt.savefig(f"{PLOT_DIR}/{filename}", dpi=180)
    plt.close()
    print(f"Gespeichert: {PLOT_DIR}/{filename}")


if __name__ == "__main__":
    os.makedirs(PLOT_DIR, exist_ok=True)
    test_results = load_json(f"{OUTPUT_DIR}/test_results.json")
    translation_results = load_json(f"{OUTPUT_DIR}/translation_consistency.json")

    metric_heatmap(
        test_results,
        "f1",
        "f1_heatmap.png",
        "F1-Score nach Sprache und Emotion",
    )
    metric_heatmap(
        test_results,
        "mcc",
        "mcc_heatmap.png",
        "Matthews Correlation Coefficient nach Sprache und Emotion",
    )
    translation_heatmap(translation_results)
