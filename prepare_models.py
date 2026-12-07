"""Download the models and build the local search index ahead of time.

Optional: run once (python prepare_models.py) so the first question in the app is fast.
Needs no API key: it uses local embeddings, the reranker and the OCR model only.
"""
from tower.knowledge import KnowledgeBase
from tower.vision import ocr_reader

kb = KnowledgeBase("local")                         # builds and caches the FAISS index in index_cache/
kb.reranker.score([("warm up", "warm up")])         # downloads the cross-encoder
ocr_reader()                                        # downloads the EasyOCR models
print(f"Ready: {len(kb.chunks)} chunks indexed, reranker and OCR models downloaded.")
