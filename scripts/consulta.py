"""Hace una pregunta a un método y muestra la respuesta y de dónde salió cada fragmento.

Uso (desde la raíz del repo):
    python scripts/consulta.py fixed "tu pregunta"
    python scripts/consulta.py auto_merging "tu pregunta"
"""

import argparse

from chunking_benchmark.config import load_config
from chunking_benchmark.evaluation import consultar
from chunking_benchmark.methods import METODOS, get_metodo
from chunking_benchmark.models import configure_models


def main():
    ap = argparse.ArgumentParser(description="Consulta un método y muestra las fuentes")
    ap.add_argument("metodo", choices=list(METODOS))
    ap.add_argument("pregunta")
    ap.add_argument("--config", help="ruta a otro yaml de configuración")
    args = ap.parse_args()

    cfg = load_config(args.config)
    configure_models(cfg)
    consultar(get_metodo(args.metodo).get_query_engine(cfg), args.pregunta)


if __name__ == "__main__":
    main()