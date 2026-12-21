"""Indexado compartido por los tres métodos.

Cada método (fixed, sentence_window, auto_merging) solo decide CÓMO trocear el texto.
Todo lo demás es igual para los tres y vive aquí:
  - embeddings por lotes con barra de progreso,
  - checkpoints y reanudación si el proceso se interrumpe,
  - detección de índices obsoletos (si cambia la configuración, los embeddings o los PDF).

Requisito: llamar antes a models.configure_models(cfg), porque el embedding usa Settings.embed_model.
"""

import hashlib
import json
import shutil

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from tqdm import tqdm

from .config import index_dir, resolve

COMPLETO = "COMPLETO"                 # marcador: el índice terminó de construirse
META = "meta.json"                    # huella de la configuración + estadísticas
IDS = "ids_a_embeber.json"            # ids de los nodos a embeber, en orden
PROGRESO = "progreso.json"            # cuántos nodos llevan ya su embedding


# ----------------------------------------------------------------------
# HUELLA: detecta si un índice guardado ya no corresponde a la configuración
# ----------------------------------------------------------------------
def _huella(cfg: dict, params: dict) -> str:
    """Solo entra lo que cambia el CONTENIDO del índice (parámetros de chunking, modelo de
    embeddings, bloques y PDF). Parámetros de consulta como similarity_top_k no deben entrar:
    cambiarlos no obliga a reindexar."""
    d = cfg["data"]
    extensiones = tuple(e.lower() for e in d.get("extensions", [".pdf"]))
    carpeta = resolve(d["documents"])
    ficheros = sorted(
        (p.name, p.stat().st_size)
        for p in carpeta.rglob("*")
        if p.is_file() and p.suffix.lower() in extensiones
    )
    base = {
        "params": params,
        "embed_model": cfg["ollama"]["embed_model"],
        "block_size": d.get("block_size", 20_000),
        "ficheros": ficheros,
    }
    return hashlib.sha256(json.dumps(base, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------
# PERSISTENCIA
# ----------------------------------------------------------------------
def _checkpoint(index: VectorStoreIndex, ruta, hechos: int) -> None:
    """Primero se guarda el índice y después el contador: si el proceso muere entre ambos,
    el contador se queda bajo y simplemente se re-embeben algunos nodos (no se duplican,
    porque el vector store indexa por id)."""
    index.storage_context.persist(persist_dir=str(ruta))
    (ruta / PROGRESO).write_text(json.dumps({"hechos": hechos}), encoding="utf-8")


def _cargar(ruta) -> VectorStoreIndex:
    return load_index_from_storage(StorageContext.from_defaults(persist_dir=str(ruta)))


def cargar_indice(cfg: dict, nombre: str) -> VectorStoreIndex:
    """Carga un índice ya construido (sin construir nada)."""
    ruta = index_dir(cfg, nombre)
    if not (ruta / COMPLETO).exists():
        raise FileNotFoundError(
            f"El índice '{nombre}' no está completo en {ruta}. Ejecuta antes build_indexes.py."
        )
    return _cargar(ruta)


def leer_meta(cfg: dict, nombre: str) -> dict:
    """Estadísticas del índice (nodos totales, nodos embebidos, parámetros) para el informe."""
    meta = index_dir(cfg, nombre) / META
    return json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}


# ----------------------------------------------------------------------
# CONSTRUCCIÓN
# ----------------------------------------------------------------------
def construir_o_cargar(cfg: dict, nombre: str, params: dict, crear_nodos,
                       forzar: bool = False) -> VectorStoreIndex:
    """Devuelve el índice del método `nombre`, construyéndolo solo si hace falta.

    params       parámetros de chunking del método (entran en la huella).
    crear_nodos  función sin argumentos que devuelve (todos, a_embeber):
                   todos       nodos que van al docstore (en auto-merging incluye los padres)
                   a_embeber   nodos que se embeben y entran al vector store (las hojas)
                 En fixed y sentence_window ambas listas son la misma.
    forzar       True = borra el índice anterior y empieza de cero.
    """
    ruta = index_dir(cfg, nombre)
    huella = _huella(cfg, params)
    meta_path = ruta / META

    # 1) ¿El índice guardado sigue siendo válido?
    if ruta.exists() and (forzar or (meta_path.exists() and
            json.loads(meta_path.read_text(encoding="utf-8")).get("huella") != huella)):
        motivo = ("reconstrucción pedida" if forzar else
                  "cambió el chunking, el modelo de embeddings o los PDF")
        print(f"[indexing:{nombre}] {motivo}: se borra el índice anterior")
        shutil.rmtree(ruta)
    ruta.mkdir(parents=True, exist_ok=True)

    # 2) Índice ya terminado: se carga y listo
    if (ruta / COMPLETO).exists():
        print(f"[indexing:{nombre}] Cargando índice desde {ruta}")
        return _cargar(ruta)

    # 3) Reanudar un índice parcial, o empezar de cero
    if (ruta / PROGRESO).exists() and (ruta / IDS).exists():
        storage_context = StorageContext.from_defaults(persist_dir=str(ruta))
        ids = json.loads((ruta / IDS).read_text(encoding="utf-8"))
        hechos = json.loads((ruta / PROGRESO).read_text(encoding="utf-8"))["hechos"]
        index = load_index_from_storage(storage_context)
        a_embeber = [storage_context.docstore.get_node(i) for i in ids]
        print(f"[indexing:{nombre}] Índice parcial encontrado. Reanudando en {hechos}/{len(a_embeber)}")
    else:
        print(f"[indexing:{nombre}] Construyendo índice nuevo en {ruta}")
        todos, a_embeber = crear_nodos()
        print(f"[indexing:{nombre}] {len(todos)} nodos totales, {len(a_embeber)} a embeber")

        storage_context = StorageContext.from_defaults()
        storage_context.docstore.add_documents(todos)
        index = VectorStoreIndex(nodes=[], storage_context=storage_context)
        hechos = 0

        (ruta / IDS).write_text(json.dumps([n.node_id for n in a_embeber]), encoding="utf-8")
        meta_path.write_text(json.dumps({
            "huella": huella,
            "params": params,
            "nodos_totales": len(todos),
            "nodos_embebidos": len(a_embeber),
        }, indent=2, default=str), encoding="utf-8")
        _checkpoint(index, ruta, hechos)

    # 4) Embeddings por lotes con barra de progreso
    lote_tam = cfg["indexing"].get("batch_size", 100)
    cada = cfg["indexing"].get("checkpoint_every", 5)
    pendientes = a_embeber[hechos:]

    with tqdm(total=len(a_embeber), initial=hechos, desc=f"Embeddings [{nombre}]", unit="nodo") as barra:
        for n_lote, inicio in enumerate(range(0, len(pendientes), lote_tam), start=1):
            lote = pendientes[inicio:inicio + lote_tam]
            index.insert_nodes(lote)
            hechos += len(lote)
            barra.update(len(lote))
            if n_lote % cada == 0:
                _checkpoint(index, ruta, hechos)

    # 5) Guardado final + marcador de índice completo
    _checkpoint(index, ruta, hechos)
    (ruta / COMPLETO).write_text("ok", encoding="utf-8")
    print(f"[indexing:{nombre}] Índice completo guardado en {ruta}")
    return index