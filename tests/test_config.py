"""Tests of the Hydra configuration and of its link with dvc.yaml."""
from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize

from tracking import flat_params

ROOT = Path(__file__).parent.parent
MODELS = sorted(p.stem for p in (ROOT / "config" / "model").glob("*.yaml"))


def load_config(overrides=()):
    with initialize(version_base="1.3", config_path="../config"):
        return compose(config_name="config", overrides=list(overrides))

def test_five_classes():
    cfg = load_config()
    assert sorted(cfg.data.classes) == ["business", "entertainment", "politics", "sport", "tech"]


def test_split_sizes_are_valid():
    cfg = load_config()
    assert 0 < cfg.split.test_size < 1
    assert 0 < cfg.split.val_size < 1


def test_dvc_pipeline_trains_every_model():
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    assert sorted(stages["train"]["foreach"]) == MODELS
    assert sorted(stages["evaluate"]["foreach"]) == MODELS


def test_flat_params_for_mlflow():
    params = flat_params(load_config(["model=logreg"]))
    assert params["model.C"] == 2.0
    assert params["preprocessing.normalizer"] == "lemma"
