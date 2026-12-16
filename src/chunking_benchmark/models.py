from llama_index.core.settings import Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama


def get_llm(cfg: dict) -> Ollama:
    o = cfg["ollama"]
    return Ollama(
        model=o["llm_model"],
        base_url=o["base_url"],
        request_timeout=o.get("request_timeout", 500.0),
        temperature=o.get("temperature", 0.0),   # 0 = respuestas reproducibles entre métodos
    )


def get_embed_model(cfg: dict) -> OllamaEmbedding:
    o = cfg["ollama"]
    return OllamaEmbedding(
        model_name=o["embed_model"],
        base_url=o["base_url"],
        embed_batch_size=o.get("embed_batch_size", 32),
    )


def configure_models(cfg: dict) -> None:
    """Fija el LLM y los embeddings globales de LlamaIndex.
    Todos los métodos los comparten, así la comparación es justa."""
    Settings.llm = get_llm(cfg)
    Settings.embed_model = get_embed_model(cfg)


def get_judge_provider(cfg: dict):
    """Proveedor de TruLens (LiteLLM + Ollama) que actúa de juez en las métricas."""
    from trulens.providers.litellm import LiteLLM   # import tardío: solo se carga al evaluar

    return LiteLLM(
        model_engine=f"ollama/{cfg['judge']['model']}",
        api_base=cfg["ollama"]["base_url"],
    )