"""
Routes a user message to the tool that should handle it.

Primary path: the small from-scratch DistilBERT classifier trained by
scripts/train_intent_classifier.py (models/intent_classifier/), loaded here
with `transformers`/`torch` purely from local files (no network call).

Fallback path: if the model hasn't been trained yet (fresh clone, before
running the training script), a keyword heuristic keeps the agent usable
out of the box, the same way the base RAG app falls back to an offline
mock generator when no LLM API key is configured.
"""
import re
from pathlib import Path
from typing import Dict, Tuple

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "intent_classifier"

_CALC_PATTERN = re.compile(r"[-+/*]|times|plus|minus|divided|product|sum of|difference between|quotient")
_NUMBER_PATTERN = re.compile(r"\d")
_SUMMARY_WORDS = ("summar", "tl;dr", "overview", "recap", "gist", "main points", "key takeaway")
_DOC_WORDS = ("document", "report", "paper", "pdf", "text", "file", "uploaded", "page", "source material")


class IntentRouter:
    """Classifies a user message into one of: document_qa, calculator, summarize, out_of_scope."""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.id2label = None
        self.backend = "keyword_heuristic"
        self._try_load_model()

    def _try_load_model(self):
        if not MODEL_DIR.exists():
            return
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
            self.model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
            self.model.eval()
            self.id2label = self.model.config.id2label
            self.backend = "ml_classifier"
            self._torch = torch
        except Exception:
            # Any failure (missing deps, corrupt files, etc.) -> keep the heuristic fallback.
            self.model = None
            self.backend = "keyword_heuristic"

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """Returns (intent, confidence, per_class_scores)."""
        if self.model is not None:
            return self._predict_ml(text)
        return self._predict_heuristic(text)

    def _predict_ml(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        torch = self._torch
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=32)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        scores = {self.id2label[i]: round(p, 4) for i, p in enumerate(probs)}
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return self.id2label[best_idx], round(probs[best_idx], 4), scores

    def _predict_heuristic(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        t = text.lower()
        if any(w in t for w in _SUMMARY_WORDS):
            return "summarize", 0.6, {"summarize": 0.6}
        if _CALC_PATTERN.search(t) and _NUMBER_PATTERN.search(t):
            return "calculator", 0.6, {"calculator": 0.6}
        if any(w in t for w in _DOC_WORDS) or t.strip().endswith("?"):
            return "document_qa", 0.5, {"document_qa": 0.5}
        return "out_of_scope", 0.5, {"out_of_scope": 0.5}
