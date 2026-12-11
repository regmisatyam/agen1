"""Long-term memory across runs, backed by mem0 (https://github.com/mem0ai/mem0).

Each run recalls what earlier runs learned (findings, hypotheses, experiment results,
lessons) and stores its own. Memory is optional: without mem0 installed, or if it fails,
research continues without it. mem0 calls are blocking, so they run in a worker thread
with a timeout, one at a time."""
import asyncio
import importlib.util
import json
import logging
import os
from pathlib import Path
import threading


MODES = ("auto", "local", "cloud", "off")
# provider: (default model, vector size)
EMBEDDERS = {
    "fastembed": ("BAAI/bge-small-en-v1.5", 384),
    "huggingface": ("sentence-transformers/all-MiniLM-L6-v2", 384),
    "ollama": ("nomic-embed-text", 768),
    "lmstudio": ("text-embedding-nomic-embed-text-v1.5", 768),
    "openai": ("text-embedding-3-small", 1536),
}
INSTALL_HINT = "uv tool install --force 'agen1[all]' (or pip install 'agen1[memory]')"


def memory_dir(value=None):
    return Path(value or os.getenv("AGEN1_MEMORY_DIR") or Path.home() / ".agen1" / "memory").expanduser().resolve()


def embedder_config(llm_base_url):
    """mem0 embedder settings from AGEN1_MEMORY_EMBEDDER=provider[:model], plus the vector size."""
    spec = os.getenv("AGEN1_MEMORY_EMBEDDER", "fastembed")
    provider, _, model = spec.partition(":")
    if provider not in EMBEDDERS:
        raise ValueError(f"AGEN1_MEMORY_EMBEDDER provider must be one of {', '.join(EMBEDDERS)}; got {provider!r}")
    default_model, default_dims = EMBEDDERS[provider]
    dims = os.getenv("AGEN1_MEMORY_EMBEDDER_DIMS")
    dims = int(dims) if dims else (default_dims if not model or model == default_model else None)
    if dims is None:
        raise ValueError(f"Set AGEN1_MEMORY_EMBEDDER_DIMS to the vector size of embedding model {model!r}")
    config = {"model": model or default_model, "embedding_dims": dims}
    url = os.getenv("AGEN1_MEMORY_EMBEDDER_URL")
    if provider == "openai":
        config["openai_base_url"] = url or llm_base_url
        config["api_key"] = os.getenv("AGEN1_MEMORY_EMBEDDER_KEY") or os.getenv("LOCAL_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "local"
    elif provider == "ollama":
        config["ollama_base_url"] = url or "http://127.0.0.1:11434"
    elif provider == "lmstudio":
        config["lmstudio_base_url"] = url or "http://127.0.0.1:1234/v1"
    if provider == "fastembed":
        # fastembed sizes itself from the model; passing dims only matters to the vector store.
        config.pop("embedding_dims")
    return {"provider": provider, "config": config}, dims


def mem0_config(base_url, model, directory, config_file=None):
    """A local mem0 configuration: the research model for optional fact extraction,
    a local embedder, and an on-disk Qdrant store inside the memory directory."""
    if config_file:
        return json.loads(Path(config_file).expanduser().read_text(encoding="utf-8"))
    embedder, dims = embedder_config(base_url)
    return {
        "llm": {"provider": "openai", "config": {"model": model, "openai_base_url": base_url,
                                                 "api_key": os.getenv("LOCAL_LLM_API_KEY") or "local",
                                                 "temperature": 0.1, "max_tokens": 2000}},
        "embedder": embedder,
        # The vector size is part of the name, so switching embedders starts a fresh collection.
        "vector_store": {"provider": "qdrant", "config": {"collection_name": f"agen1_{dims}", "path": str(directory / "qdrant"),
                                                          "on_disk": True, "embedding_model_dims": dims}},
        "history_db_path": str(directory / "history.db"),
    }


def prepare_import(directory):
    """mem0 writes to ~/.mem0 and sends usage telemetry at import unless told otherwise."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.environ.setdefault("MEM0_DIR", str(directory))
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    # mem0 warns about optional NLP packages on every start; agen1 journals real failures itself.
    logging.getLogger("mem0").setLevel(logging.ERROR)


def open_backend(mode, base_url, model, directory=None, config_file=None):
    """Return (backend, description). Raises ImportError when mem0 is missing."""
    # Check before creating any directory: without mem0, memory must leave no trace.
    if importlib.util.find_spec("mem0") is None:
        raise ImportError("mem0 is not installed")
    if mode == "cloud":
        if not os.getenv("MEM0_API_KEY"):
            raise ValueError("--memory cloud needs MEM0_API_KEY (from app.mem0.ai)")
        prepare_import(memory_dir(directory))
        from mem0 import MemoryClient
        return MemoryClient(), "mem0 platform (cloud)"
    directory = memory_dir(directory)
    prepare_import(directory)
    from mem0 import Memory as Mem0
    config = mem0_config(base_url, model, directory, config_file)
    try:
        backend = Mem0.from_config(config)
    except ImportError as e:
        # mem0 itself is present; a provider package such as fastembed is not.
        raise RuntimeError(f"{e} Install the memory extra: {INSTALL_HINT}") from e
    return backend, f"mem0 local at {directory} (embedder {config['embedder']['provider']})"


def results_of(value):
    """mem0 returns {"results": [...]}; older versions returned a bare list."""
    if isinstance(value, dict):
        value = value.get("results", [])
    return value if isinstance(value, list) else []


class Memory:
    def __init__(self, backend=None, user="agen1", journal=None, infer=False, timeout=60, description="off"):
        self.backend, self.user, self.journal, self.infer = backend, user, journal, infer
        self.timeout, self.description = timeout, description
        self.enabled = backend is not None
        self.failures = 0
        self.stored = 0
        self.last_error = ""
        self.lock = threading.Lock()

    @classmethod
    def open(cls, config, journal):
        """Memory for a run; disabled (never fatal) if mem0 is missing or fails to start."""
        mode = getattr(config, "memory", "off")
        if mode == "off" or config.demo:
            return cls(journal=journal, description="off" if mode == "off" else "off (demo)")
        try:
            backend, description = open_backend(mode, config.base_url, config.model, config.memory_dir, config.memory_config)
        except ImportError:
            message = f"mem0 is not installed; long-term memory is off. Install it with: {INSTALL_HINT}"
            journal.event("memory", "error" if mode != "auto" else "status", message)
            return cls(journal=journal, description="off (mem0 not installed)")
        except Exception as e:
            journal.event("memory", "error", f"Long-term memory unavailable, continuing without it: {type(e).__name__}: {e}")
            return cls(journal=journal, description=f"off ({type(e).__name__})")
        journal.event("memory", "status", f"Long-term memory on: {description}; namespace {config.memory_user!r}")
        return cls(backend, config.memory_user, journal, config.memory_infer, description=description)

    def close(self):
        """Release the store. A local store's folder is locked while any client has it open,
        even within one process, so a later run would otherwise find it in use."""
        backend, self.backend, self.enabled = self.backend, None, False
        if backend is None:
            return
        # A call that timed out may still be running in its thread; do not wait on it for long.
        locked = self.lock.acquire(timeout=5)
        try:
            # mem0's own close() releases only its history database, not the vector store.
            stores = (backend, getattr(getattr(backend, "vector_store", None), "client", None),
                      getattr(getattr(backend, "_telemetry_vector_store", None), "client", None))
            for store in stores:
                try:
                    if callable(getattr(store, "close", None)):
                        store.close()
                except Exception:
                    pass
        finally:
            if locked:
                self.lock.release()

    def call(self, method, *args, **kwargs):
        with self.lock:
            return getattr(self.backend, method)(*args, **kwargs)

    async def guarded(self, method, *args, **kwargs):
        if not self.enabled:
            return None
        try:
            result = await asyncio.wait_for(asyncio.to_thread(self.call, method, *args, **kwargs), timeout=self.timeout)
            self.failures = 0
            return result
        except Exception as e:
            self.failures += 1
            self.last_error = f"{type(e).__name__}: {e}"
            if self.journal:
                self.journal.event("memory", "error", f"mem0 {method} failed: {type(e).__name__}: {e}")
            if self.failures >= 3:
                self.enabled = False
                if self.journal:
                    self.journal.event("memory", "recovery", "Three memory failures in a row; long-term memory is off for the rest of this session")
            return None

    async def recall(self, query, limit=8):
        """Memories relevant to the query, most relevant first, as plain dicts."""
        found = await self.guarded("search", str(query)[:1000], top_k=limit, filters={"user_id": self.user})
        memories = []
        for item in results_of(found):
            if isinstance(item, dict) and item.get("memory"):
                metadata = item.get("metadata") or {}
                memories.append({"memory": str(item["memory"])[:2000], "kind": metadata.get("kind"), "topic": metadata.get("topic"),
                                 "score": round(item["score"], 3) if isinstance(item.get("score"), (int, float)) else None})
        return memories

    async def remember(self, text, kind, **metadata):
        text = " ".join(str(text).split())
        if not text:
            return False
        if self.journal:
            text = self.journal.clean(text)
        result = await self.guarded("add", text[:4000], user_id=self.user, infer=self.infer,
                                    metadata={"app": "agen1", "kind": kind, **{k: str(v)[:300] for k, v in metadata.items()}})
        if result is None:
            return False
        self.stored += 1
        return True
