import os
from pathlib import Path

import git
import mlflow
import pandas as pd
import requests
import yaml
from omegaconf import OmegaConf

def setup_mlflow(cfg):
    uri = cfg.mlflow.tracking_uri
    try:
        requests.get(f"{uri}/health", timeout=2).raise_for_status()
    except requests.RequestException:
        print(f"MLflow server not reachable at {uri}: logging to {cfg.mlflow.fallback_uri}")
        uri = cfg.mlflow.fallback_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

def lineage_tags(cfg):
    repo = git.Repo(search_parent_directories=True)
    dvc_file = yaml.safe_load(Path(f"{cfg.data.raw}.dvc").read_text())
    return {
        "git_commit": repo.head.commit.hexsha,
        "git_dirty": str(repo.is_dirty(path="src") or repo.is_dirty(path="conf")),
        "data_md5": dvc_file["outs"][0]["md5"],
        "model": cfg.model.name,
        "dvc_exp_name": os.environ.get("DVC_EXP_NAME", ""),
    }

def flat_params(cfg):
    params = OmegaConf.to_container(cfg, resolve=True)
    return pd.json_normalize(params, sep=".").iloc[0].to_dict()
