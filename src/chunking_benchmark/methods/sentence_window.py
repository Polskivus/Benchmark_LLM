"""Sentence window retrieval.

Se indexa y se busca por frases sueltas (precisión al recuperar), pero al LLM se le da cada
frase con las `window_size` frases vecinas a cada lado (contexto al generar).
"""

from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor

from ..config import method_config
from ..data import cargar_documentos
from ..indexing import construir_o_cargar, cargar_indice

NOMBRE = "sentence_window"
VENTANA = "window"
TEXTO_ORIGINAL = "original_text"

def _params(cfg: dict) -> dict:
    return {"window_size": method_config(cfg, NOMBRE)["window_size"]}

def build_index(cfg: dict, forzar: bool = False) -> VectorStoreIndex:
    p = _params(cfg)

    def crear_nodos():
        parser = SentenceWindowNodeParser.from_defaults(
            window_size=p["window_size"],
            window_metadata_key=VENTANA,
            original_text_metadata_key=TEXTO_ORIGINAL,
        )
        nodos = parser.get_nodes_from_documents(cargar_documentos(cfg))
        return nodos, nodos

    return construir_o_cargar(cfg, NOMBRE, p, crear_nodos, forzar)

def get_query_engine(cfg: dict, index: VectorStoreIndex = None):
    index = index or cargar_indice(cfg, NOMBRE)
    top_k = method_config(cfg, NOMBRE)["similarity_top_k"]
    return index.as_query_engine(
        similarity_top_k=top_k,
        node_postprocessors=[MetadataReplacementPostProcessor(target_metadata_key=VENTANA)],
    )