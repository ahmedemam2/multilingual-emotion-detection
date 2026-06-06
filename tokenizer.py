from datasets import load_from_disk
from transformers import AutoTokenizer

MODEL_NAME = "xlm-roberta-base"
MAX_LENGTH = 256
SAVE_PATH  = "./cached_datasets"
EMOTION_LABELS = ["joy", "sadness", "fear", "anger", "surprise", "disgust"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def load_splits():
    hf_train = load_from_disk(f"{SAVE_PATH}/train_set")
    hf_val   = load_from_disk(f"{SAVE_PATH}/validation_set")
    hf_test  = load_from_disk(f"{SAVE_PATH}/test_set")
    return hf_train, hf_val, hf_test

def tokenize_and_encode(batch):
    encoding = tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    # print(batch.keys())
    encoding["labels"] = [
        [float(batch[label][i]) for label in EMOTION_LABELS]
        for i in range(len(batch["text"]))
    ]
    return encoding

def apply_tokenization(hf_train, hf_val, hf_test):
    keep_cols = ["input_ids", "attention_mask", "labels"]

    splits = {}
    for name, ds in [("train", hf_train), ("val", hf_val), ("test", hf_test)]:
        ds = ds.map(tokenize_and_encode, batched=True)
        ds = ds.remove_columns([c for c in ds.column_names if c not in keep_cols])
        ds.set_format("torch")
        splits[name] = ds

    return splits["train"], splits["val"], splits["test"]

if __name__ == "__main__":
    hf_train, hf_val, hf_test = load_splits()
    # lengths = [
    # len(tokenizer(text)["input_ids"]) 
    # for text in hf_train["text"]
    # ]

    # print(max(lengths))
    # print(sum(l > 128 for l in lengths)) 256 wäre besser für diesen Datensatz.
    tokenized_train, tokenized_val, tokenized_test = apply_tokenization(hf_train, hf_val, hf_test)

    print(f"Train:  {len(tokenized_train)} Beispiele")
    print(f"Val:    {len(tokenized_val)} Beispiele")
    print(f"Test:   {len(tokenized_test)} Beispiele")
    print("\nBeispiel Token:")
    print(tokenized_train[0])
    tokenized_train.save_to_disk(f"{SAVE_PATH}/tokenized_train")
    tokenized_val.save_to_disk(f"{SAVE_PATH}/tokenized_val")
    tokenized_test.save_to_disk(f"{SAVE_PATH}/tokenized_test")
    print("Tokenisierte Daten gespeichert!")