# Sentiment classification with limited text data

Can weighting terms reduce false positives when only 60 labelled reviews are available?

| Representation | Macro F1 | False positives | False negatives |
|---|---:|---:|---:|
| Counts | 0.5823 | 14 | 11 |
| TF-IDF | 0.6811 | 7 | 12 |

TF-IDF halved false positives while missing one additional positive example. Each example contributes one out-of-fold prediction. A single five-fold split of 30 reviews per class is too small to claim a general advantage.

## Protocol

Use identical stratified folds (seed 42) and logistic regression for both representations. Fit vocabulary, unigram/bigram cutoffs and weights only within the training fold. Reject exact duplicates after case and outer whitespace normalisation. Inspect [confusion matrices](results.json) in label order 0, 1.

Input CSV columns are text_raw and label_source (0 negative, 1 positive).

## Run locally

Use Python 3.12 in a fresh virtual environment from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python study.py /path/to/scenario2_taskA_raw_text.csv
```

## Provenance and scope

Reanalysis of the labelled IMDb sample used in database coursework. AI-assisted evaluation code. Original reviews, MongoDB connection details and notebook outputs are excluded.
