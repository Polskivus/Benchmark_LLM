"""Registro de métodos de chunking.

Cada módulo expone NOMBRE, build_index(cfg) y get_query_engine(cfg), así que el resto del
proyecto los recorre en bucle sin saber qué hace cada uno por dentro.
"""
from . import auto_merging, fixed, sentence_window

METODOS = {m.NOMBRE: m for m in (fixed, sentence_window, auto_merging)}

def get_metodo(nombre: str):
    try:
        return METODOS[nombre]
    except KeyError:
        raise KeyError(f"Método desconocido '{nombre}'. Disponibles: {', '.join(METODOS)}") from None