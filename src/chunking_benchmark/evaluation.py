"""Evaluación y trazabilidad.

Por ahora solo contiene la trazabilidad de fuentes (de qué PDF y página sale cada fragmento
y si hubo fusión). Las métricas de TruLens y el runner se añaden en el paso 7.
"""


def _es_padre(node) -> bool:
    """En auto-merging, un nodo con hijos es un padre: significa que se fusionaron hojas."""
    return bool(getattr(node, "child_nodes", None))


def _paginas(meta: dict) -> str:
    ini, fin = meta.get("page_start"), meta.get("page_end")
    if ini is None:
        return "página n/d"
    return f"p. {ini}" if ini == fin else f"pp. {ini}-{fin}"


def mostrar_fuentes(response, max_chars: int = 200) -> None:
    nodos = response.source_nodes
    print(f"\n--- {len(nodos)} fragmentos usados ---")
    for i, nws in enumerate(nodos, start=1):
        node = nws.node
        meta = node.metadata or {}
        tipo = "FUSIONADO (padre)" if _es_padre(node) else "fragmento"
        score = f"{nws.score:.3f}" if nws.score is not None else "n/d"
        texto = node.get_content().replace("\n", " ")
        print(f"[{i}] {tipo} | score {score} | {len(texto)} caracteres")
        print(f"    {meta.get('file_name', 'desconocido')} ({_paginas(meta)})")
        print(f"    {texto[:max_chars]}{'...' if len(texto) > max_chars else ''}")


def consultar(engine, pregunta: str):
    print(f"\nPregunta: {pregunta}")
    response = engine.query(pregunta)
    print(f"\nRespuesta: {response}")
    mostrar_fuentes(response)
    return response