# Emotion Classification Pipeline


This repository contains a full pipeline for multi-label emotion classification using the BRIGHTER emotion categories dataset. It includes dataset preparation, tokenization, model training, evaluation, and reporting.


## Project Overview


The system is built to classify text into six emotion categories:
- `joy`
- `sadness`
- `fear`
- `anger`
- `surprise`
- `disgust`


The pipeline uses `xlm-roberta-base` from Hugging Face and supports multilingual evaluation for English and German.


## Repository Structure


- `main.py` - Download and prepare dataset splits. Creates cached splits in `cached_datasets/`.
- `tokenizer.py` - Load saved dataset splits, tokenize text, and convert labels for training.
- `train.py` - Train the sequence classification model and save the best model to `model_output/best_model`.
- `evaluate.py` - Load the saved model and run evaluation on the combined test set plus English/German splits.
- `report.py` - Generate performance plots from evaluation results saved in `model_output/test_results.json`.
- `requirements.txt` - Python package dependencies.
- `.gitignore` - Excludes large and generated artifacts like `emotion_env/`, `cached_datasets/`, `model_output/`, and `experiments/`.


## Requirements


The project expects Python and the following packages:


- `datasets`
- `pandas`
- `numpy`
- `transformers`
- `torch`
- `accelerate`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `shap`
- `lime`


Install the dependencies with:


```bash
pip install -r requirements.txt
```


## Recommended Setup


1. Create and activate a virtual environment if needed:


```bash
python -m venv emotion_env
# Windows PowerShell
emotion_env\Scripts\Activate.ps1
# Windows CMD
emotion_env\Scripts\activate.bat
```


2. Install dependencies:


```bash
pip install -r requirements.txt
```


## Pipeline Usage


### 1. Prepare the dataset


Run `main.py` to download the BRIGHTER dataset and create dataset splits:


```bash
python main.py
```


This saves:
- `cached_datasets/train_set`
- `cached_datasets/validation_set`
- `cached_datasets/test_set`


### 2. Train the model


Run `train.py` to train the model with tokenized data:


```bash
python train.py
```


Output files:
- `model_output/best_model/`
- `model_output/eval_results.json`


### 3. Evaluate the model


After training, run `evaluate.py` to assess performance on the test set and language-specific splits:


```bash
python evaluate.py
```


This writes:
- `model_output/test_results.json`


### 4. Generate report plots


Run `report.py` to create visualizations from the evaluation results:


```bash
python report.py
```


This saves:
- `model_output/plots/per_label_f1.png`
- `model_output/plots/macro_f1_comparison.png`


## Notes


- The current pipeline is optimized for multi-label classification using sigmoid outputs and a threshold of `0.5`.
- `train.py` uses `macro_f1` as the main metric and also computes per-label F1 and MCC.
- The `.gitignore` file already excludes large artifacts like `model_output/`, `cached_datasets/`, and the Python virtual environment.



