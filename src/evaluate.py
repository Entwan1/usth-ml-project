import json
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import mlflow
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from wordcloud import WordCloud
from tracking import setup_mlflow

@hydra.main(config_path="../config", config_name="config", version_base="1.3")
def main(cfg):
    name = cfg.model.name
    predictions = pd.read_csv(Path(cfg.models_dir) / name / "predictions.csv")
    test = pd.read_csv(Path(cfg.data.processed) / "test.csv")
    actual, predicted = predictions["actual"], predictions["predicted"]

    metrics = {
        "accuracy": round(accuracy_score(actual, predicted), 4),
        "macro_f1": round(f1_score(actual, predicted, average="macro"), 4),
    }
    metrics_dir = Path(cfg.reports_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{name}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"{name}: {metrics}")
    print(classification_report(actual, predicted, digits=4))

    plots_dir = Path(cfg.reports_dir) / "plots" / name
    plots_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(plots_dir / "confusion.csv", index=False)

    ConfusionMatrixDisplay.from_predictions(actual, predicted, labels=list(cfg.data.classes), xticks_rotation=45)
    plt.title(f"Confusion matrix - {name}")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=120)
    plt.close()

    errors = test.loc[actual != predicted, "text_clean"].fillna("")
    print(f"{len(errors)} misclassified articles out of {len(test)}")
    if len(errors) > 0:
        cloud = WordCloud(width=800, height=400, background_color="white").generate(" ".join(errors))
        cloud.to_file(plots_dir / "errors_wordcloud.png")
    else:
        plt.figure(figsize=(8, 4))
        plt.text(0.5, 0.5, "No misclassified articles", ha="center", va="center", fontsize=20)
        plt.axis("off")
        plt.savefig(plots_dir / "errors_wordcloud.png")
        plt.close()

    setup_mlflow(cfg)
    run_id = (Path(cfg.models_dir) / name / "mlflow_run_id.txt").read_text().strip()
    try:
        run = mlflow.start_run(run_id=run_id)
    except mlflow.exceptions.MlflowException:
        print(f"MLflow run {run_id} not found here: logging to a new run")
        run = mlflow.start_run(run_name=f"{name}-evaluate", tags={"train_run_id": run_id})
    with run:
        mlflow.log_artifacts(str(plots_dir), artifact_path="plots")
        mlflow.log_text(classification_report(actual, predicted, digits=4), "classification_report.txt")


if __name__ == "__main__":
    main()
