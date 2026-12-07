"""Central settings: data paths, model names and limits."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Hugging Face's fast "xet" downloader can hang on Windows; use the normal one.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_DIR = Path(__file__).resolve().parent.parent

# The instructor's starter pack (data only): a copy inside the project (used when deployed),
# else the one next to it. Override with TOWER_DATA_ROOT if you move it.
_BUNDLED = PROJECT_DIR / "starter_pack" / "Tower_Site_Workshop"
DATA_ROOT = Path(
    os.environ.get("TOWER_DATA_ROOT",
                   _BUNDLED if _BUNDLED.exists() else PROJECT_DIR.parent / "starter_pack" / "Tower_Site_Workshop")
).resolve()

KB_DIR = DATA_ROOT / "knowledge_base"
KB_FILES = {  # file name -> document type prefix used in its section IDs
    "equipment_manual.txt": "EM",
    "troubleshooting_guide.txt": "TG",
    "safety_escalation_sop.txt": "SOP",
}
SITE_REGISTER_CSV = DATA_ROOT / "data" / "site_register.csv"
INCIDENTS_CSV = DATA_ROOT / "data" / "incident_history.csv"
ARTIFACT_CATALOGUE_JSON = DATA_ROOT / "data" / "artifact_catalogue.json"
IMAGES_DIR = DATA_ROOT / "images"

# Evaluation files: used ONLY by the evaluation module, never indexed or shown to the agent.
TEST_CASES_CSV = DATA_ROOT / "evaluation" / "test_cases.csv"
SECTION_INDEX_JSON = DATA_ROOT / "evaluation" / "section_index.json"

INDEX_CACHE_DIR = PROJECT_DIR / "index_cache"
UPLOAD_DIR = PROJECT_DIR / "uploads"
RESULTS_DIR = PROJECT_DIR / "results"

# The agent's chat model. Groq (free, fast) by default; Gemini still supported.
PROVIDERS = {
    # Groq production models with tool calling (console.groq.com/docs/models, checked Dec 2026). Free-tier
    # limits are per model, so the backups also add daily capacity.
    "groq": {"model": "openai/gpt-oss-120b", "key": "GROQ_API_KEY", "rps": 0.5,
             "fallbacks": ["llama-3.3-70b-versatile", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]},
    "gemini": {"model": "gemini-3.5-flash", "key": "GOOGLE_API_KEY", "rps": 0.15, "fallbacks": []},
}
LLM_PROVIDER = os.environ.get("TOWER_LLM_PROVIDER", "groq")
LLM_MODEL = os.environ.get("TOWER_LLM_MODEL", PROVIDERS[LLM_PROVIDER]["model"])
DEFAULT_EMBEDDINGS = os.environ.get("TOWER_EMBEDDINGS", "local")  # "local" = free, no API quota; or "gemini"
GEMINI_EMBED_MODEL = "models/gemini-embedding-001"
LOCAL_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 80
TOP_K = 4            # chunks returned to the agent per knowledge search
CANDIDATES = 10      # chunks each retriever passes to the reranker
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


@dataclass
class Settings:
    """Runtime choices, set from the Streamlit sidebar or the evaluation CLI."""
    api_key: str = ""                   # key for the chat model's provider
    provider: str = LLM_PROVIDER        # "groq" or "gemini"
    llm_model: str = LLM_MODEL
    google_api_key: str = ""            # only needed for Gemini embeddings
    embeddings: str = DEFAULT_EMBEDDINGS  # "local" (sentence-transformers, free) or "gemini" (API)
    use_vision: bool = False            # cross-check OCR with the chat model's vision
    requests_per_second: float = PROVIDERS[LLM_PROVIDER]["rps"]
    max_tool_calls: int = 8             # bounded agent execution

    @property
    def recursion_limit(self) -> int:
        # each tool round trip = model step + tool step; +3 for the final answer
        return self.max_tool_calls * 2 + 3
