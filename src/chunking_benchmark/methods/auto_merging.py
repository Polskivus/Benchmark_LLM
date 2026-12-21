"""Auto-merging retrieval sobre chunking jerárquico.

El texto se parte en un árbol (p. ej. 2048 -> 512 -> 128 tokens). Solo se embeben las hojas,
pero el docstore guarda todos los niveles. Al recuperar, si suficientes hojas hermanas caen en
el mismo padre, el retriever las sustituye por el padre (más contexto).
"""

from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import AutoMergingRetriever

from ..config import method_config
from ..data import cargar_documentos
from ..indexing import cargar_indice, construir_o_cargar

NOMBRE = "auto_merging"

def _params(cfg: dict) -> dict:
    return {"chunk_sizes": list(method_config(cfg, NOMBRE)["chunk_sizes"])}

def build_index(cfg: dict, forzar: bool = False) -> VectorStoreIndex:
    p = _params(cfg)

    def crear_nodos():
        parser = HierarchicalNodeParser.from_defaults(chunk_sizes=p["chunk_sizes"])
        todos = parser.get_nodes_from_documents(cargar_documentos(cfg))
        # Todos los niveles al docstore (necesario para fusionar); solo las hojas se embeben.
        return todos, get_leaf_nodes(todos)

    return construir_o_cargar(cfg, NOMBRE, p, crear_nodos, forzar)

def get_query_engine(cfg: dict, index: VectorStoreIndex = None, verbose: bool = None):
    """verbose=True imprime "Merging N nodes into parent node" cada vez que se fusiona.
    Por defecto sale de `verbose` en la config del método (True si no existe)."""
    
    index = index or cargar_indice(cfg, NOMBRE)
    m = method_config(cfg, NOMBRE)
    if verbose is None:
        verbose = m.get("verbose", True)

    base_retriever = index.as_retriever(similarity_top_k=m["similarity_top_k"])
    retriever = AutoMergingRetriever(base_retriever, index.storage_context, verbose=verbose)
    return RetrieverQueryEngine.from_args(retriever)