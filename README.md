# Sentiment classification with limited text data

![Out-of-fold predictions for 60 reviews](figure.svg)

Can weighting terms reduce false positives when only 60 labelled reviews are available?

| Representation | Macro F1 | False positives | False negatives |
|---|---:|---:|---:|
| Counts | 0.5823 | 14 | 11 |
| TF-IDF | 0.6811 | 7 | 12 |

TF-IDF halved false positives while missing one additional positive example. Each example contributes one out-of-fold prediction. A single five-fold split of 30 reviews per class is too small to claim a general advantage.

## Which mistakes changed?

Of the 30 negative reviews, the count model classified 16 correctly and TF-IDF classified 23 correctly. Of the 30 positive reviews, the corresponding counts were 19 and 18. If the cost of missing a positive exceeds seven times the cost of a false positive, the count model would incur less total cost on these predictions. That threshold is specific to this sample.

## Protocol

Use identical stratified folds (seed 42) and logistic regression for both representations. Fit vocabulary, unigram/bigram cutoffs and weights only within the training fold. Reject exact duplicates after case and outer whitespace normalisation. Inspect [confusion matrices](results.json) in label order 0, 1.

Input CSV columns are text_raw and label_source (0 negative, 1 positive).

## Reading the errors

Rows show actual labels and columns show predictions. TF-IDF correctly identified 23 of 30 negative reviews and 18 of 30 positive reviews. The aggregate test recomputes macro F1 from both confusion matrices. These counts cannot identify which reviews changed predictions or establish significance.

The chart can be regenerated without private records. Install the optional plotting dependency with `python -m pip install matplotlib==3.10.8` and run `python figure.py` from the repository root.

## Run locally

Use Python 3.12 in a fresh virtual environment from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python study.py /path/to/scenario2_taskA_raw_text.csv
```

## Provenance and scope

Reanalysis of the labelled IMDb sample used in database coursework. Original reviews, MongoDB connection details and notebook outputs are excluded.
