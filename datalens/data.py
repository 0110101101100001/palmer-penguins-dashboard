"""Carga, normalização e metadados do dataset."""
import os
from functools import lru_cache

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "penguins.csv")

NUMERIC = ["culmen_length_mm", "culmen_depth_mm", "flipper_length_mm", "body_mass_g"]
CATEGORICAL = ["island", "sex"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "species"
SPECIES = ["Adelie", "Chinstrap", "Gentoo"]
ISLANDS = ["Biscoe", "Dream", "Torgersen"]
SEXES = ["MALE", "FEMALE"]

LABELS = {
    "culmen_length_mm": "Comprimento do Bico (mm)",
    "culmen_depth_mm": "Profundidade do Bico (mm)",
    "flipper_length_mm": "Comprimento da Nadadeira (mm)",
    "body_mass_g": "Massa Corporal (g)",
    "island": "Ilha",
    "sex": "Sexo",
    "species": "Espécie",
}

MARCADORES_NULOS = {"", ".", "NA", "N/A", "NaN", "nan", "null", "NULL", "None", "-", "?"}


def normalizar(df: pd.DataFrame) -> pd.DataFrame:
    """Converte marcadores textuais de ausência ('.', '', 'NA'...) em NaN."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        s = df[col].str.strip()
        df[col] = s.mask(s.isin(MARCADORES_NULOS))
    return df


@lru_cache(maxsize=1)
def dados_brutos() -> pd.DataFrame:
    return pd.read_csv(CSV_PATH)


@lru_cache(maxsize=1)
def dados_limpos() -> pd.DataFrame:
    return normalizar(dados_brutos()).dropna().reset_index(drop=True)


def xy(features=None):
    df = dados_limpos()
    return df[list(features or FEATURES)], df[TARGET]


def to_py(obj):
    """Converte tipos NumPy/pandas e NaN em tipos serializáveis em JSON."""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_py(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
