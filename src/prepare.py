from pathlib import Path

import hydra
import pandas as pd
from sklearn.model_selection import train_test_split

from text_cleaning import download_nltk_data, make_cleaner


@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg):
    download_nltk_data()

    df = pd.read_csv(cfg.data.raw)
    df["text"] = df["text"].fillna("")
    print(f"{len(df)} articles loaded from {cfg.data.raw}")

    clean = make_cleaner(cfg.preprocessing.normalizer, cfg.preprocessing.remove_stopwords)
    df["text_clean"] = df["text"].apply(clean)

    train, test = train_test_split(
        df,
        test_size=cfg.split.test_size,
        random_state=cfg.seed,
        stratify=df["category"],   # same class shares in train and test
    )

    out_dir = Path(cfg.data.processed)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    print(f"train: {len(train)} rows, test: {len(test)} rows -> {out_dir}")


if __name__ == "__main__":
    main()
