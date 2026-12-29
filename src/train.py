from pathlib import Path

import hydra
import joblib
import mlflow
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB

from tracking import flat_params, lineage_tags, setup_mlflow

def train_classical(cfg, out_dir):
    features = Path(cfg.data.features)
    X_train = sparse.load_npz(features / "X_train.npz")
    X_test = sparse.load_npz(features / "X_test.npz")
    y_train = pd.read_csv(Path(cfg.data.processed) / "train.csv")["category"]

    if cfg.model.name == "logreg":
        model = LogisticRegression(C=cfg.model.C, max_iter=cfg.model.max_iter, random_state=cfg.seed)
    else:
        model = MultinomialNB(alpha=cfg.model.alpha)

    model.fit(X_train, y_train)
    joblib.dump(model, out_dir / "model.joblib")
    return model.predict(X_test)


def train_lstm(cfg, out_dir):
    import keras
    from keras import layers
    from sklearn.model_selection import train_test_split

    keras.utils.set_random_seed(cfg.seed)
    m = cfg.model
    classes = list(cfg.data.classes)

    train = pd.read_csv(Path(cfg.data.processed) / "train.csv")
    test = pd.read_csv(Path(cfg.data.processed) / "test.csv")
    texts = train["text_clean"].fillna("").to_numpy(dtype=object) 
    labels = train["category"].map(classes.index).to_numpy() 

    X_tr, X_val, y_tr, y_val = train_test_split(
        texts, labels, test_size=cfg.split.val_size, random_state=cfg.seed, stratify=labels
    )

    vectorize = layers.TextVectorization(max_tokens=m.vocab_size, output_sequence_length=m.max_len)
    vectorize.adapt(X_tr)  # vocabulary learnt on the training texts only

    model = keras.Sequential([
        keras.Input(shape=(1,), dtype="string"),
        vectorize,                                   # text -> max_len integers
        layers.Embedding(m.vocab_size, m.emb_dim),   # integer -> vector of emb_dim numbers
        layers.SpatialDropout1D(m.spatial_dropout),
        layers.Bidirectional(layers.LSTM(m.units)),
        layers.Dropout(m.dropout),
        layers.Dense(64, activation="relu"),
        layers.Dropout(m.dropout),
        layers.Dense(len(classes), activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=m.learning_rate),
        loss="sparse_categorical_crossentropy",     # labels are integers, not one-hot vectors
        metrics=["accuracy"],
    )
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=m.patience, restore_best_weights=True
    )
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=m.epochs,
        batch_size=m.batch_size,
        callbacks=[early_stopping],
    )

    model.save(out_dir / "model.keras")
    curves = pd.DataFrame(history.history)
    curves.insert(0, "epoch", range(1, len(curves) + 1))
    curves.to_csv(out_dir / "history.csv", index=False)  # learning curves, plotted by DVC

    probabilities = model.predict(test["text_clean"].fillna("").to_numpy(dtype=object), verbose=0)
    return [classes[i] for i in probabilities.argmax(axis=1)]


@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg):
    out_dir = Path(cfg.models_dir) / cfg.model.name
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_mlflow(cfg)
    with mlflow.start_run(run_name=cfg.model.name) as run:
        mlflow.set_tags(lineage_tags(cfg))
        mlflow.log_params(flat_params(cfg))

        if cfg.model.name == "lstm":
            predicted = train_lstm(cfg, out_dir)
        else:
            predicted = train_classical(cfg, out_dir)

        test = pd.read_csv(Path(cfg.data.processed) / "test.csv")
        actual = test["category"]
        pd.DataFrame({"actual": actual, "predicted": predicted}).to_csv(out_dir / "predictions.csv", index=False)

        mlflow.log_metrics({
            "accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, average="macro"),
        })
        if cfg.model.name == "lstm":  # one point per epoch, shown as curves in the MLflow UI
            for _, row in pd.read_csv(out_dir / "history.csv").iterrows():
                values = {f"epoch_{name}": value for name, value in row.drop("epoch").items()}
                mlflow.log_metrics(values, step=int(row["epoch"]))

        (out_dir / "mlflow_run_id.txt").write_text(run.info.run_id)
        mlflow.log_artifacts(str(out_dir), artifact_path="model")
        mlflow.log_artifacts(str(Path(HydraConfig.get().runtime.output_dir) / ".hydra"), artifact_path="hydra")

    print(f"Model '{cfg.model.name}' saved in {out_dir} (MLflow run {run.info.run_id})")


if __name__ == "__main__":
    main()
