import logging

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

# ---------- Logging ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------- Application ----------
app = FastAPI(title="Churn Prediction API", version="1.0")

# ---------- Chargement du modèle depuis le disque ----------
MODEL_PATH = "model.joblib"

try:
    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded from %s", MODEL_PATH)
except Exception as e:
    logger.error("Impossible de charger le modèle (%s) : %s", MODEL_PATH, e)
    raise RuntimeError(
        f"Modèle introuvable ou illisible : vérifiez MODEL_PATH ({MODEL_PATH})"
    ) from e

# Ordre des colonnes attendu par le modèle
FEATURE_ORDER = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography_Germany",
    "Geography_Spain",
]


# ---------- Schémas (définis AVANT la route) ----------
class InputData(BaseModel):
    features: dict

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": {
                    "CreditScore": 619,
                    "Gender": 0,
                    "Age": 42,
                    "Tenure": 2,
                    "Balance": 0.0,
                    "NumOfProducts": 1,
                    "HasCrCard": 1,
                    "IsActiveMember": 1,
                    "EstimatedSalary": 101348.88,
                    "Geography_Germany": 0,
                    "Geography_Spain": 0,
                }
            }
        }
    )


class PredictionOutput(BaseModel):
    prediction: int
    message: str
    churn_probability: float | None = None
    risk_level: str | None = None


# ---------- Routes ----------
@app.get("/")
def root():
    return {"status": "ok", "message": "Churn Prediction API"}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: InputData):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features (dict): Un dictionnaire contenant les caractéristiques du client.

    Returns:
        dict: Un dictionnaire avec la prédiction du modèle (0 = reste, 1 = quitte),
        un message lisible, la probabilité de départ et le niveau de risque.

    Raises:
        HTTPException: Si une erreur survient pendant la prédiction.
    """
    try:
        # Colonnes attendues par le modèle (sinon ordre par défaut)
        columns = list(getattr(model, "feature_names_in_", FEATURE_ORDER))

        missing = [c for c in columns if c not in data.features]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Features manquantes : {missing}",
            )

        df = pd.DataFrame([data.features])[columns]
        prediction = int(model.predict(df)[0])

        probability = None
        risk_level = None
        if hasattr(model, "predict_proba"):
            probability = round(float(model.predict_proba(df)[0][1]), 2)
            if probability < 0.30:
                risk_level = "faible"
            elif probability < 0.60:
                risk_level = "moyen"
            else:
                risk_level = "élevé"

        message = (
            "Le client va quitter la banque"
            if prediction == 1
            else "Le client va rester dans la banque"
        )

        logger.info("Prediction=%s | proba=%s", prediction, probability)

        return {
            "prediction": prediction,
            "message": message,
            "churn_probability": probability,
            "risk_level": risk_level,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Erreur pendant la prédiction : %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la prédiction : {e}",
        )
