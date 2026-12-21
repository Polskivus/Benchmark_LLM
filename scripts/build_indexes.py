"""Construye (o reanuda, o carga) los índices de los métodos.

Uso (desde la raíz del repo):
    python scripts/build_indexes.py                    # los tres métodos
    python scripts/build_indexes.py fixed              # solo uno
    python scripts/build_indexes.py fixed auto_merging
    python scripts/build_indexes.py fixed --forzar     # borra el índice y lo rehace

Si se interrumpe (Ctrl+C, Ollama caído...), volver a lanzar el mismo comando continúa
donde se quedó.
"""

import argparse
import time

from chunking_benchmark.config import load_config
from chunking_benchmark.methods import METODOS, get_metodo
from chunking_benchmark.models import configure_models


def main():
    ap = argparse.ArgumentParser(description="Construye los índices del benchmark")
    ap.add_argument("metodos", nargs="*", default=list(METODOS),
                    help=f"métodos a construir (por defecto todos): {', '.join(METODOS)}")
    ap.add_argument("--forzar", action="store_true", help="borrar el índice y reconstruirlo")
    ap.add_argument("--config", help="ruta a otro yaml de configuración")
    args = ap.parse_args()

    cfg = load_config(args.config)
    configure_models(cfg)

    for nombre in args.metodos:
        inicio = time.time()
        get_metodo(nombre).build_index(cfg, forzar=args.forzar)
        print(f"[build] {nombre} listo en {time.time() - inicio:.0f} s\n")


if __name__ == "__main__":
    main()