import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

# config.py -> chunking_benchmark -> src -> raíz del repo
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "benchmark.yaml"

load_dotenv(ROOT / ".env")   # si no existe .env, no pasa nada


def resolve(path) -> Path:
    """Convierte una ruta relativa de la config en absoluta, desde la raíz del repo."""
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_config(path=None) -> dict:
    ruta = Path(path) if path else DEFAULT_CONFIG
    with open(ruta, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Las variables de entorno (.env) tienen prioridad sobre el yaml
    url = os.getenv("OLLAMA_URL")
    if url:
        cfg["ollama"]["base_url"] = url

    return cfg


def method_config(cfg: dict, nombre: str) -> dict:
    return cfg["methods"][nombre]


def index_dir(cfg: dict, nombre: str) -> Path:
    """Carpeta donde se persiste el índice de un método."""
    return resolve(cfg["indexing"]["indexes_dir"]) / nombre