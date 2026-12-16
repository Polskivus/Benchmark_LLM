from collections import OrderedDict

from llama_index.core import Document, SimpleDirectoryReader

from .config import resolve

MIN_CHARS_PAGINA = 20   # una página con menos texto se considera vacía (p. ej. escaneada sin OCR)
CLAVES_META = ["file_name", "page_start", "page_end", "offset"]


def preparar_documentos(directorio, max_chars: int = 20_000,
                        extensiones=(".pdf",)) -> list[Document]:
    """Lee todos los PDF de una carpeta y los agrupa en bloques de páginas completas.

    - Cada bloque tiene ~max_chars caracteres como máximo (evita el TimeoutError de NLTK
      con textos enormes) y nunca parte una página por la mitad.
    - Los metadatos son pocos y cortos a propósito: cuentan para el tamaño del chunk,
      y en las hojas de 128 tokens pesan.
        file_name              PDF de origen
        page_start / page_end  páginas que abarca el bloque
        offset                 posición del bloque dentro del texto del PDF
    - No se embeben ni se envían al LLM: solo sirven para trazar de dónde sale cada fragmento.
    """
    paginas = SimpleDirectoryReader(
        input_dir=str(directorio),
        required_exts=list(extensiones),
        recursive=True,
    ).load_data()

    # Agrupar páginas por PDF conservando el orden
    por_fichero: "OrderedDict[str, list]" = OrderedDict()
    for p in paginas:
        por_fichero.setdefault(p.metadata.get("file_name", "desconocido"), []).append(p)

    documentos, sin_texto = [], {}
    for nombre, pags in por_fichero.items():
        validas = []
        for i, p in enumerate(pags, start=1):
            texto = (p.text or "").strip()
            etiqueta = str(p.metadata.get("page_label", i))
            if len(texto) < MIN_CHARS_PAGINA:
                sin_texto.setdefault(nombre, []).append(etiqueta)
            else:
                validas.append((etiqueta, texto))

        actual, longitud, inicio, pos = [], 0, 0, 0
        for etiqueta, texto in validas:
            if actual and longitud + len(texto) > max_chars:
                documentos.append(_crear_bloque(nombre, actual, inicio))
                actual, longitud, inicio = [], 0, pos
            actual.append((etiqueta, texto))
            longitud += len(texto) + 2
            pos += len(texto) + 2
        if actual:
            documentos.append(_crear_bloque(nombre, actual, inicio))

    print(f"[data] {len(por_fichero)} PDF -> {len(documentos)} bloques")
    for nombre, etiquetas in sin_texto.items():
        print(f"[data] AVISO {nombre}: {len(etiquetas)} páginas sin texto (¿escaneadas?): {etiquetas[:10]}")
    return documentos


def _crear_bloque(nombre, paginas, offset) -> Document:
    return Document(
        text="\n\n".join(t for _, t in paginas),
        metadata={
            "file_name": nombre,
            "page_start": paginas[0][0],
            "page_end": paginas[-1][0],
            "offset": offset,
        },
        excluded_embed_metadata_keys=CLAVES_META,
        excluded_llm_metadata_keys=CLAVES_META,
    )


def cargar_documentos(cfg: dict) -> list[Document]:
    """Documentos del benchmark, idénticos para los tres métodos."""
    d = cfg["data"]
    return preparar_documentos(
        resolve(d["documents"]),
        d.get("block_size", 20_000),
        d.get("extensions", [".pdf"]),
    )


def cargar_preguntas(cfg: dict) -> list[str]:
    """Una pregunta por línea; se ignoran las líneas vacías y las que empiezan por #."""
    ruta = resolve(cfg["data"]["questions"])
    with open(ruta, "r", encoding="utf-8") as f:
        return [
            linea.strip()
            for linea in f
            if linea.strip() and not linea.strip().startswith("#")
        ]