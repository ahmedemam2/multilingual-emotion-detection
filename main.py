import pandas as pd
from datasets import load_dataset, concatenate_datasets, Dataset
from sklearn.model_selection import train_test_split

EMOTION_LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]
SAVE_PATH = "./cached_datasets"

def load_data():
    dataset_eng = load_dataset("brighter-dataset/BRIGHTER-emotion-categories", "eng")
    dataset_deu = load_dataset("brighter-dataset/BRIGHTER-emotion-categories", "deu")
    return dataset_eng, dataset_deu

def prepare_splits(dataset_eng, dataset_deu):
    df_eng = dataset_eng["train"].to_pandas()
    df_deu = dataset_deu["train"].to_pandas()
    df_eng["language"] = "eng"
    df_deu["language"] = "deu"
    df_full = pd.concat([df_eng, df_deu], ignore_index=True)

    df_train, df_val = train_test_split(
        df_full, test_size=0.2, random_state=42, stratify=df_full["language"]
    )

    hf_train = Dataset.from_pandas(df_train)
    hf_val   = Dataset.from_pandas(df_val)

    # Test-Set mit Sprache markieren
    df_test_eng = dataset_eng["dev"].to_pandas()
    df_test_deu = dataset_deu["dev"].to_pandas()
    df_test_eng["language"] = "eng"
    df_test_deu["language"] = "deu"
    df_test = pd.concat([df_test_eng, df_test_deu], ignore_index=True)
    hf_test = Dataset.from_pandas(df_test)

    # Pandas-Index-Artefakt entfernen
    for ds in [hf_train, hf_val, hf_test]:
        if "__index_level_0__" in ds.column_names:
            ds = ds.remove_columns(["__index_level_0__"])

    return hf_train, hf_val, hf_test

def save_splits(hf_train, hf_val, hf_test):
    hf_train.save_to_disk(f"{SAVE_PATH}/train_set")
    hf_val.save_to_disk(f"{SAVE_PATH}/validation_set")
    hf_test.save_to_disk(f"{SAVE_PATH}/test_set")
    print(f"Train: {len(hf_train)} | Val: {len(hf_val)} | Test: {len(hf_test)}")

# None-Werte in disgust mit 0 ersetzen
def fix_none_labels(example):
    for label in EMOTION_LABELS:
        if example[label] is None:
            example[label] = 0
    return example


if __name__ == "__main__":
    dataset_eng, dataset_deu = load_data()
    hf_train, hf_val, hf_test = prepare_splits(dataset_eng, dataset_deu)
    hf_train = hf_train.map(fix_none_labels)
    hf_val   = hf_val.map(fix_none_labels)
    hf_test  = hf_test.map(fix_none_labels)
    save_splits(hf_train, hf_val, hf_test)
    print("Daten ist lokal gespeichert")