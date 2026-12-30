# BBC news classification: an MLOps chain

Classifies BBC news articles into five topics with a reproducible chain:
Git, Hydra, DVC and MLflow.

Author: Antoine ROURE
The report (report/report.pdf) explains the design and the results.

## Rebuild everything

Requirements: Git, Python 3.11 or 3.12, and Docker (optional, for the MLflow server).

### 1. Clone the repository and install the environment

```bash
git clone https://github.com/Entwan1/usth-ml-project.git
cd usth-ml-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start MLflow (or use the local fallback)

```bash
docker compose up -d        # UI: http://127.0.0.1:5001
```

Without Docker, nothing to do: if the server does not answer, runs are logged to ./mlflow.db.
To browse them: mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002.

### 3. Restore the data (`dvc pull`)

The DVC remote is shipped as dvc-remote-bbc.zip. Unzip it anywhere, then point DVC to the unzipped folder (the one that contains files/):

```bash
dvc remote add --local -d storage /path-unzipped-folder
dvc pull
```

### 4. Rebuild the models (dvc repro)

```bash
dvc repro     
dvc metrics show
```

## Results

Final configuration (tag final), data version 2, test set:

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Logistic Regression | 97.93% | 97.88% |
| Multinomial Naive Bayes | 98.49% | 98.38% |
| Bidirectional LSTM | 96.42% | 96.22% |

## Project structure

```text
conf/                 Hydra configuration
src/                  pipeline stages
scripts/              make_data_v2.py
tests/                pytest tests
data/raw/*.dvc        pointer to the dataset
dvc.yaml, dvc.lock    pipeline definition
docker-compose.yml    MLflow tracking server
report/               LaTeX report
```

## Useful commands

```bash
dvc dag                                                     
python src/train.py model=naive_bayes model.alpha=0.1       # change a value with Hydra
dvc exp run -S 'conf/model/logreg.yaml:C=4'                 # versioned experiment
dvc exp show --only-changed                                 # compare experiments
pytest -q                                                   # tests
```

## Data versions

| Git tag | Data |
| --- | --- |
| data-v1 | original dataset (2,225 articles) |
| data-v2 | empty texts and duplicated articles removed (scripts/make_data_v2.py) |
| final | data v2 with the best configuration |

Go back to a version: git checkout data-v1 && dvc checkout.

Every MLflow run is tagged with git_commit and data_md5: git checkout <git_commit> && dvc checkout restores the exact code and data of that run.