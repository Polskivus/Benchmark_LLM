"""Chunking de tamaño fijo: el baseline.

Corta el texto cada `chunk_size` tokens (con `chunk_overlap` de solapamiento), sin respetar
frases ni estructura. Se busca y se devuelve al LLM el mismo trozo.
"""

from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import TokenTextSplitter

from ..config import method_config
from ..data import cargar_documentos
from ..indexing import cargar_indice, construir_o_cargar

NOMBRE = "fixed"

def _params(cfg: dict) -> dict:
    m = method_config(cfg, NOMBRE)
    return {"chunk_size": m["chunk_size"], "chunk_overlap": m["chunk_overlap"]}

def build_index(cfg: dict, forzar: bool = False) -> VectorStoreIndex:
    p = _params(cfg)

    def crear_nodos():
        parser = TokenTextSplitter(
            chunk_size=p["chunk_size"],
            chunk_overlap=p["chunk_overlap"],
            separator=" ",
        )
        nodos = parser.get_nodes_from_documents(cargar_documentos(cfg))
        return nodos, nodos

    return construir_o_cargar(cfg, NOMBRE, p, crear_nodos, forzar)

def get_query_engine(cfg: dict, index: VectorStoreIndex = None):
    index = index or cargar_indice(cfg, NOMBRE)
    top_k = method_config(cfg, NOMBRE)["similarity_top_k"]
    return index.as_query_engine(similarity_top_k=top_k)