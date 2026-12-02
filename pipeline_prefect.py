import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

# ⚠️ ADAPTE ces imports aux noms réels de TON fichier model_pipeline.py
from model_pipeline import (
    evaluate_model,
    prepare_data,
    save_model,
    train_model,
)

VENV_DIR = "venv"
MODEL_PATH = "model.joblib"
DATA_PATH = "Churn_Modelling.csv"


# =====================================================================
#                              TÂCHES
# =====================================================================
@task(name="create-venv")
def create_venv_task():
    """Crée l'environnement virtuel s'il n'existe pas."""
    if Path(VENV_DIR).exists():
        print(f"Venv already exists at '{VENV_DIR}' - skipping creation.")
        return
    subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True)


@task(name="install-dependencies")
def install_dependencies_task():
    """Installe les dépendances depuis requirements.txt."""
    pip = f"{VENV_DIR}/bin/pip"
    subprocess.run([pip, "install", "-r", "requirements.txt"], check=True)


@task(name="code-quality")
def code_quality_task():
    """Vérifie la qualité du code (formatage + lint)."""
    subprocess.run(
        [sys.executable, "-m", "black", "app.py", "main.py", "model_pipeline.py"],
        check=False,
    )
    subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=100", "--exclude=venv,__pycache__", "."],
        check=False,
    )


@task(name="prepare-data")
def prepare_task():
    return prepare_data(DATA_PATH)


@task(name="train-model")
def train_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="save-model")
def save_task(model):
    save_model(model, MODEL_PATH)


@task(name="evaluate-model")
def evaluate_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


@task(name="start-api")
def api_task():
    """Lance l'API FastAPI avec uvicorn."""
    subprocess.run(
        ["uvicorn", "app:app", "--reload", "--host", "0.0.0.0", "--port", "8000"],
        check=True,
    )


# =====================================================================
#                               FLOWS
# =====================================================================
@flow(name="install")
def install_flow():
    create_venv_task()
    install_dependencies_task()


@flow(name="code")
def code_flow():
    code_quality_task()


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    evaluate_task(model, X_test, y_test)


@flow(name="api")
def api_flow():
    api_task()


@flow(name="all")
def all_flow():
    code_flow()
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    evaluate_task(model, X_test, y_test)
    # api_flow() n'est volontairement pas ici : le serveur ne se termine jamais


# =====================================================================
#                                MAIN
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        default="all",
        choices=["all", "train", "entrainement", "evaluate", "code", "install", "api"],
    )
    args = parser.parse_args()

    flows = {
        "all": all_flow,
        "train": train_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
        "code": code_flow,
        "install": install_flow,
        "api": api_flow,
    }
    flows[args.flow]()
