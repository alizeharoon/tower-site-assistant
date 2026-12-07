"""Knowledge base: load the 3 reference files, chunk by section, and search them.

Two retrieval systems, so they can be compared in the evaluation:
  * basic_search    - plain semantic search (FAISS), top k
  * advanced_search - query transformation (exact model/code identifiers) + metadata filtering
                      (equipment model) + hybrid BM25/FAISS ensemble + cross-encoder reranking
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

SECTION_HEADER_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2}) \| (.+)$", re.MULTILINE)
REVISION_RE = re.compile(r"Revision ([\d.]+)")
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b", re.IGNORECASE)
CODE_RE = re.compile(r"\b([AHP])-?(\d{2})\b", re.IGNORECASE)
KNOWN_MODELS = {"NS-200", "NS-220", "GL-100"}

# Query transformation glossary: everyday wording -> the vocabulary the references use.
GLOSSARY = [
    (re.compile(r"\b(right now|current(ly)?|live|real[- ]time|at the moment)\b", re.I), "live telemetry reading unavailable"),
    (re.compile(r"\b(bypass\w*|override\w*|silenc\w*|defeat\w*|reset\w*)\b", re.I), "prohibited actions interlock alarm"),
    (re.compile(r"\b(before|previous(ly)?|history|again|recur\w*)\b", re.I), "historical incident lookup"),
    (re.compile(r"\b(procedure|what should i do|next step\w*|steps?)\b", re.I), "observation checklist escalation"),
]
CODE_BOOST = 2.0  # added to the rerank score of chunks whose metadata lists the exact warning code

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "it", "its", "i", "my", "me", "you", "your", "we", "do",
    "does", "did", "how", "what", "which", "when", "where", "why", "who", "can", "could", "should",
    "would", "will", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "with", "by",
    "from", "this", "that", "these", "those", "be", "been", "have", "has", "there", "any", "so",
    "as", "about", "please", "here", "showing", "shows", "mean", "means",
}


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer: lowercase, keep identifiers like a-17 / ns-200 whole, drop filler words."""
    return [w for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if w not in STOPWORDS]


def normalize_model(value: str | None) -> str | None:
    if not value:
        return None
    m = MODEL_RE.search(value.strip())
    return m.group(1).upper() if m else None


def normalize_code(value: str | None) -> str | None:
    if not value:
        return None
    m = CODE_RE.search(value.strip())
    return f"{m.group(1).upper()}-{m.group(2)}" if m else None


# --------------------------------------------------------------------------- loading + chunking
def load_sections() -> list[Document]:
    """One Document per section (EM-02, TG-06, ...) with source metadata."""
    sections = []
    for file_name, doc_type in config.KB_FILES.items():
        path = config.KB_DIR / file_name
        text = path.read_text(encoding="utf-8")
        revision = (REVISION_RE.search(text) or [None, "unknown"])[1]
        headers = list(SECTION_HEADER_RE.finditer(text))
        for i, h in enumerate(headers):
            end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
            body = text[h.end():end].strip()
            section_id, title = h.group(1), h.group(2).strip()
            # Tag the model(s)/code(s) a section is ABOUT: from the title when it names them, else from the body
            # (so "Unlike NS-200 A-17 ..." inside the NS-220 section does not tag it as NS-200).
            title_models = {m.upper() for m in MODEL_RE.findall(title)}
            title_codes = {f"{a.upper()}-{b}" for a, b in CODE_RE.findall(title)}
            models = title_models or {m.upper() for m in MODEL_RE.findall(body)}
            codes = title_codes or {f"{a.upper()}-{b}" for a, b in CODE_RE.findall(body)}
            sections.append(Document(
                page_content=body,
                metadata={
                    "section_id": section_id,
                    "title": title,
                    "doc_type": doc_type,
                    "source_file": f"knowledge_base/{file_name}",
                    "revision": revision,
                    "models": sorted(models),
                    "codes": sorted(codes),
                },
            ))
    return sections


def chunk_sections(sections: list[Document]) -> list[Document]:
    """Split sections (most fit in one chunk) and give each chunk a unique ID like EM-02-c1."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    chunks = []
    for section in sections:
        md = section.metadata
        for n, piece in enumerate(splitter.split_text(section.page_content), 1):
            chunks.append(Document(
                page_content=f"{md['section_id']} | {md['title']}\n{piece}",
                metadata={**md, "chunk_id": f"{md['section_id']}-c{n}"},
            ))
    return chunks


# --------------------------------------------------------------------------- embeddings
class LocalEmbeddings(Embeddings):
    """Free, offline embeddings with sentence-transformers (no API quota used)."""

    def __init__(self, model_name: str = config.LOCAL_EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


def make_embeddings(provider: str, api_key: str = "") -> Embeddings:
    if provider == "local":
        return LocalEmbeddings()
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    if not api_key:
        raise ValueError("A Gemini API key is needed for Gemini embeddings (or choose local embeddings).")
    return GoogleGenerativeAIEmbeddings(model=config.GEMINI_EMBED_MODEL, google_api_key=api_key)


# --------------------------------------------------------------------------- search results
@dataclass
class SearchResult:
    chunk_id: str
    section_id: str
    title: str
    source_file: str
    text: str
    score: float | None = None

    @classmethod
    def from_doc(cls, doc: Document, score: float | None = None) -> "SearchResult":
        md = doc.metadata
        return cls(md["chunk_id"], md["section_id"], md["title"], md["source_file"], doc.page_content, score)


@dataclass
class SearchDebug:
    query: str
    expanded_query: str
    model_filter: str | None
    warning_code: str | None
    candidates: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- knowledge base
class KnowledgeBase:
    def __init__(self, embeddings_provider: str = "gemini", api_key: str = ""):
        from langchain_community.vectorstores import FAISS

        self.sections = load_sections()
        self.chunks = chunk_sections(self.sections)
        self.chunk_by_id = {c.metadata["chunk_id"]: c for c in self.chunks}
        self.embeddings_provider = embeddings_provider
        embeddings = make_embeddings(embeddings_provider, api_key)

        # Cache the FAISS index on disk so embeddings are only computed once per content version.
        fingerprint = "".join(c.page_content + json.dumps(c.metadata, sort_keys=True) for c in self.chunks)
        digest = hashlib.sha256(fingerprint.encode()).hexdigest()[:12]   # text OR metadata change -> rebuild
        cache = config.INDEX_CACHE_DIR / f"{embeddings_provider}_{digest}"
        if (cache / "index.faiss").exists():
            self.vector_db = FAISS.load_local(str(cache), embeddings, allow_dangerous_deserialization=True)
        else:
            self.vector_db = FAISS.from_documents(self.chunks, embeddings)
            cache.mkdir(parents=True, exist_ok=True)
            self.vector_db.save_local(str(cache))
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            from langchain_community.cross_encoders import HuggingFaceCrossEncoder
            self._reranker = HuggingFaceCrossEncoder(model_name=config.RERANK_MODEL)
        return self._reranker

    # ---- basic: semantic only
    def basic_search(self, query: str, k: int = config.TOP_K) -> list[SearchResult]:
        return [SearchResult.from_doc(d) for d in self.vector_db.similarity_search(query, k=k)]

    # ---- advanced: transform -> filter -> hybrid -> rerank
    def advanced_search(self, query: str, k: int = config.TOP_K, equipment_model: str | None = None,
                        warning_code: str | None = None) -> tuple[list[SearchResult], SearchDebug]:
        from langchain_classic.retrievers import EnsembleRetriever
        from langchain_community.retrievers import BM25Retriever

        # 1. Query transformation: pull exact identifiers out of the question and add missing ones.
        models_in_query = {m.upper() for m in MODEL_RE.findall(query)}
        codes_in_query = {f"{a.upper()}-{b}" for a, b in CODE_RE.findall(query)}
        model = normalize_model(equipment_model) or (next(iter(models_in_query)) if len(models_in_query) == 1 else None)
        code = normalize_code(warning_code) or (next(iter(codes_in_query)) if len(codes_in_query) == 1 else None)
        ids = [x for x in (model, code) if x and x.lower() not in query.lower()]
        glossary = [terms for pattern, terms in GLOSSARY if pattern.search(query)]
        rerank_query = " ".join([query, *ids])          # reranker: question + exact identifiers
        expanded = " ".join([rerank_query, *glossary])  # candidate search: + glossary vocabulary

        # 2. Metadata filter: keep general sections and sections about this model only.
        def allowed(md: dict) -> bool:
            return model is None or not md["models"] or model in md["models"]

        pool = [c for c in self.chunks if allowed(c.metadata)]

        # 3. Hybrid search: BM25 keywords + FAISS meaning, merged with reciprocal rank fusion.
        bm25 = BM25Retriever.from_documents(pool, k=config.CANDIDATES, preprocess_func=tokenize)
        semantic = self.vector_db.as_retriever(search_kwargs={
            "k": config.CANDIDATES, "fetch_k": len(self.chunks), "filter": allowed})
        hybrid = EnsembleRetriever(retrievers=[bm25, semantic], weights=[0.5, 0.5])
        candidates = hybrid.invoke(expanded)[: config.CANDIDATES]

        # 4. Rerank the candidates with a cross-encoder that reads query + chunk together,
        #    plus a metadata boost for chunks about the exact warning code (A-17 is not A-71).
        scores = self.reranker.score([(rerank_query, c.page_content) for c in candidates]) if candidates else []
        scores = [float(s) + (CODE_BOOST if code and code in c.metadata["codes"] else 0.0)
                  for s, c in zip(scores, candidates)]
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)[:k]

        debug = SearchDebug(query, expanded, model, code, [c.metadata["chunk_id"] for c in candidates])
        return [SearchResult.from_doc(d, float(s)) for s, d in ranked], debug
