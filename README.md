# Automatic IT Support Ticket Classification

Hiram Zaldana — Introduction to Natural Language Processing, University of Memphis, Fall 2026.

## Overview

This project compares Bag-of-Words Multinomial Naive Bayes with TF-IDF Logistic Regression on 47,837 labeled IT support tickets across eight categories. It investigates near-duplicate leakage risk, group-aware splitting, hyperparameter tuning, bootstrap uncertainty, and classification errors.

## Files

- `AutomaticITTicketClassification_Submission.ipynb`: complete implementation and saved reference outputs.
- `requirements.txt`: pinned direct Python dependencies and notebook kernel.
- Final report (PDF): methodology, results, error analysis and limitations.
- `all_tickets_processed_improved_v3.csv`: required dataset; obtain separately if not supplied.

## Dataset

Download the IT Service Ticket Classification Dataset published by Adison Goh from https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset . Extract `all_tickets_processed_improved_v3.csv` into the same directory as the notebook. If the downloaded filename has a duplicate-download suffix such as `(4)`, remove that suffix. The expected CSV has 47,837 rows and the columns `Document` and `Topic_group`. The dataset is published under the CC0: Public Domain license, which permits reuse and redistribution. The original annotation procedures remain undocumented. Treat ticket text as potentially sensitive.

## Local setup (Windows / VS Code)

The reference run used Python 3.13.15 on Windows with VS Code. Install Python 3.13.15 and the VS Code Python and Jupyter extensions. Open the project directory in VS Code, then run these commands in its PowerShell terminal:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Open `AutomaticITTicketClassification_Submission.ipynb`, select `.venv` as the Python kernel, restart the kernel, and choose Run All. Run from the project directory: the notebook uses `Path.cwd()` to locate the CSV. If necessary, update `DATA_DIR` in Section 2.2 to the absolute dataset directory. The notebook prints the environment, dependency versions and dataset path at startup. No Google Drive mount is needed locally.

## Google Colab (alternative)

Upload the notebook to Colab and place the CSV in Google Drive. The notebook mounts Drive automatically. Update `DATA_DIR` in Section 2.2 if the CSV is not in `/content/drive/MyDrive/Intro to NLP/Project`. To request the reference scientific-library versions, upload `requirements.txt` to the Colab working directory and run `%pip install -r requirements.txt` in a temporary setup cell, restart the runtime, then run the notebook from the beginning. Colab's Python version and preinstalled dependencies may differ; the local environment is preferred for reproducing the report.

## Experimental configuration

- Random seed: 42.
- Original train/dev/test: 33,485 / 7,176 / 7,176.
- Duplicate-aware train/dev/test: 33,705 / 7,010 / 7,122.
- Near-duplicate cosine similarity threshold: 0.95; 44,784 identified groups; zero group overlap across revised partitions.
- Multinomial Naive Bayes: alpha=1.
- Logistic Regression: max_iter=1000; C candidates 0.01, 0.1, 1, 10, 100; selected by development macro F1.
- Primary metric: macro F1; uncertainty: 1,000 paired group-bootstrap resamples.

## Expected reference results

| Split | Model | Accuracy | Macro F1 |
|---|---|---:|---:|
| Original | Naive Bayes | 0.7656 | 0.7581 |
| Original | Logistic Regression (C=1) | 0.8506 | 0.8476 |
| Original | Logistic Regression (C=10) | 0.8489 | 0.8523 |
| Duplicate-aware | Naive Bayes | 0.7572 | 0.7518 |
| Duplicate-aware | Logistic Regression (C=1, default and tuned) | 0.8505 | 0.8505 |

The reference duplicate-aware macro F1 improvement is 9.87 percentage points, with paired 95% bootstrap interval [0.0824, 0.1183]. All eight categories improved. See Sections 9–11 for final evaluation, uncertainty and error analysis.

## Runtime and hardware

CPU execution is sufficient; no GPU or hosted LLM is required. As an unbenchmarked planning estimate, allow 15–60 minutes or longer on a modern multicore CPU, preferably with 16 GB RAM or more. The brute-force cosine similarity graph and bootstrap evaluation may be the slowest stages. Exact reference hardware and elapsed runtime were not recorded in the notebook.

## Reproducibility and limitations

The saved local run is the reference for the report. Earlier Colab execution selected C=10 for the duplicate-aware split; the local run selected C=1. Development scores were very close, and the exact source of the numerical variation was not established. Matching direct dependency versions and seeds does not guarantee identical results across platforms. The broad Logistic Regression advantage persisted. Transitive dependencies are not fully locked.

Full-corpus text was inspected for similarity grouping; the revised test text was therefore not completely unseen during preparation. Classification vectorizers were fitted on training data only, and test classification performance was not used for hyperparameter selection. Group separation guarantees no overlap of identified groups, not removal of all possible near-duplicates. External generalizability and deployment readiness have not been established.
