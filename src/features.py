from pathlib import Path

import hydra
import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg):
    train = pd.read_csv(Path(cfg.data.processed) / "train.csv")
    test = pd.read_csv(Path(cfg.data.processed) / "test.csv")

    vectorizer = TfidfVectorizer(
        ngram_range=(cfg.tfidf.ngram_min, cfg.tfidf.ngram_max),
        sublinear_tf=cfg.tfidf.sublinear_tf,
        norm="l2",
    )
    X_train = vectorizer.fit_transform(train["text_clean"].fillna(""))
    X_test = vectorizer.transform(test["text_clean"].fillna(""))

    out_dir = Path(cfg.data.features)
    out_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out_dir / "X_train.npz", X_train)
    sparse.save_npz(out_dir / "X_test.npz", X_test)
    joblib.dump(vectorizer, out_dir / "vectorizer.joblib")
    print(f"TF-IDF: {X_train.shape[1]} features, train {X_train.shape[0]} rows, test {X_test.shape[0]} rows")

if __name__ == "__main__":
    main()
