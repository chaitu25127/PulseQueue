"""Train the local complaint classifier (char n-gram TF-IDF + logistic regression).

Training data is generated from the hand-authored English phrase lexicon
(`backend/app/ai/lexicon.py`). Synthetic only.

Run from the repo root:
    python -m ml_training.train_complaint_nlp
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from backend.app.ai.lexicon import (
    CATEGORY_PHRASES,
    LANG_GROUPS,
    LANG_GROUP_TO_LANG,
    LEXICON_VERSION,
    PREFIXES,
    SUFFIXES,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "backend" / "app" / "ml" / "artifacts"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
MODEL_VERSION = "complaint-nlp-1.0.0"
SEED = 20261219

FILLERS = {
    "en": [" please help", " doctor please see", " it is urgent", " since some time"],
}


def build_dataset(seed: int = SEED) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    texts: list[str] = []
    labels: list[str] = []
    for category, groups in CATEGORY_PHRASES.items():
        for group in LANG_GROUPS:
            phrases = groups[group]
            prefixes, suffixes, fillers = PREFIXES[group], SUFFIXES[group], FILLERS[group]
            for phrase in phrases:
                # each base phrase produces 7 synthetic variants
                for variant in range(7):
                    pre = rng.choice(prefixes)
                    suf = rng.choice(suffixes)
                    if variant in (3, 4) and len(phrases) > 1:
                        other = rng.choice([p for p in phrases if p != phrase])
                        text = f"{pre}{phrase}, {other}{suf}"
                    elif variant == 5:
                        text = f"{pre}{phrase}{rng.choice(fillers)}{suf}"
                    else:
                        text = f"{pre}{phrase}{suf}"
                    if rng.random() < 0.12:
                        text = text.upper() if rng.random() < 0.5 else text.capitalize()
                    texts.append(" ".join(text.split()))
                    labels.append(category)
    return texts, labels


def main() -> None:
    texts, labels = build_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.18, random_state=SEED, stratify=labels
    )
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True, max_features=60000)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)
    clf = LogisticRegression(C=8.0, max_iter=2000, solver="lbfgs")
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)
    acc = float(accuracy_score(y_test, pred))
    macro_f1 = float(f1_score(y_test, pred, average="macro"))
    classes = list(clf.classes_)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "vectorizer": vectorizer,
        "classifier": clf,
        "labels": classes,
        "version": MODEL_VERSION,
        "lexicon_version": LEXICON_VERSION,
        "confidence_threshold": 0.45,
        "metrics": {"holdout_accuracy": round(acc, 4), "holdout_macro_f1": round(macro_f1, 4), "n_train": len(X_train), "n_test": len(X_test)},
    }
    out = ARTIFACTS_DIR / "complaint_nlp.joblib"
    joblib.dump(artifact, out)
    report = {
        "model_version": MODEL_VERSION,
        "lexicon_version": LEXICON_VERSION,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "holdout_accuracy": round(acc, 4),
        "holdout_macro_f1": round(macro_f1, 4),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
    }
    (REPORTS_DIR / "complaint_nlp_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[complaint_nlp] saved {out}")
    print(f"[complaint_nlp] holdout accuracy={acc:.4f} macro_f1={macro_f1:.4f} (train={len(X_train)}, test={len(X_test)})")


if __name__ == "__main__":
    main()
