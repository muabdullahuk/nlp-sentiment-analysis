"""Compare counts and TF-IDF under the same stratified folds."""
import json
import sys
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


def evaluate(df):
    labels = pd.to_numeric(df.label_source, errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError("Labels must be exactly zero or one")
    text, y = df.text_raw, labels.astype(int)
    if text.str.lower().str.strip().duplicated().any():
        raise ValueError('Group duplicate reviews before splitting')
    if set(y) != {0,1} or y.value_counts().min() < 5:
        raise ValueError('Five reviews required per binary class')
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    report = {'reviews':len(y)}
    for name, vectoriser in [('count', CountVectorizer), ('tfidf', TfidfVectorizer)]:
        pipe = make_pipeline(vectoriser(ngram_range=(1,2), min_df=2),
                             LogisticRegression(max_iter=500))
        predictions = cross_val_predict(pipe, text, y, cv=folds)
        report[name] = dict(macro_f1=round(float(f1_score(y,predictions,average='macro')),4),
                            matrix=confusion_matrix(y,predictions,labels=[0,1]).tolist())
    return report


if __name__ == '__main__':
    print(json.dumps(evaluate(pd.read_csv(sys.argv[1])),indent=2))
