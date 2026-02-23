"""
Entity Preservation Module
===========================
Detects named entities in reference and hypothesis,
then scores how well the hypothesis preserved them.

Supports pluggable backends:
  - "spacy"  : spaCy (en_core_web_sm or configurable)
  - "hf"     : HuggingFace transformers NER pipeline
  - "regex"  : Lightweight regex fallback (no extra deps)
  - "none"   : Skip entity scoring (returns perfect score)
"""

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from ..result import EntityResult


# Entity types considered critical for downstream tasks
CRITICAL_TYPES = {"PERSON", "ORG", "DATE", "TIME", "GPE", "LOC", "MONEY", "PERCENT", "CARDINAL"}


class EntityModule:

    def __init__(
        self,
        backend: str = "spacy",
        language: str = "en",
        spacy_model: Optional[str] = None,
        hf_model: Optional[str] = None,
        critical_types: Optional[Set[str]] = None,
    ) -> None:
        self.backend = backend
        self.language = language
        self.critical_types = critical_types or CRITICAL_TYPES
        self._extractor = self._build_extractor(backend, spacy_model, hf_model, language)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def compute(self, reference: str, hypothesis: str) -> EntityResult:
        ref_ents = self._extractor.extract(reference)
        hyp_ents = self._extractor.extract(hypothesis)

        # Flatten to sets of (type, normalized_text)
        ref_set = self._flatten(ref_ents)
        hyp_set = self._flatten(hyp_ents)

        # Both empty = perfect (no entities to preserve)
        if not ref_set and not hyp_set:
            return EntityResult(precision=1.0, recall=1.0, f1=1.0, critical_loss=0.0,
                ref_entities=ref_ents, hyp_entities=hyp_ents)

        tp = len(ref_set & hyp_set)
        fp = len(hyp_set - ref_set)
        fn = len(ref_set - hyp_set)

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)

        # Critical entity loss
        ref_crit = {e for e in ref_set if e[0] in self.critical_types}
        missed_crit = ref_crit - hyp_set
        critical_loss = len(missed_crit) / max(len(ref_crit), 1)

        return EntityResult(
            precision=precision,
            recall=recall,
            f1=f1,
            critical_loss=critical_loss,
            ref_entities=ref_ents,
            hyp_entities=hyp_ents,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _flatten(ents: Dict[str, List[str]]) -> Set[Tuple[str, str]]:
        result = set()
        for etype, texts in ents.items():
            for t in texts:
                result.add((etype, t.lower().strip()))
        return result

    def _build_extractor(
        self,
        backend: str,
        spacy_model: Optional[str],
        hf_model: Optional[str],
        language: str,
    ) -> "_BaseExtractor":
        if backend == "spacy":
            return _SpacyExtractor(model=spacy_model, language=language)
        elif backend == "hf":
            return _HFExtractor(model=hf_model)
        elif backend == "regex":
            return _RegexExtractor()
        elif backend == "none":
            return _NullExtractor()
        else:
            raise ValueError(
                f"Unknown NER backend: '{backend}'. "
                "Choose from 'spacy', 'hf', 'regex', 'none'."
            )


# ---------------------------------------------------------------------------
# Backend implementations
# ---------------------------------------------------------------------------

class _BaseExtractor:
    def extract(self, text: str) -> Dict[str, List[str]]:
        raise NotImplementedError


class _NullExtractor(_BaseExtractor):
    """Always returns empty entities (score will be perfect)."""
    def extract(self, text: str) -> Dict[str, List[str]]:
        return {}


class _SpacyExtractor(_BaseExtractor):

    _NLP_CACHE: dict = {}

    def __init__(self, model: Optional[str] = None, language: str = "en") -> None:
        self._model_name = model or self._default_model(language)
        self._nlp = None  # lazy load

    def _load(self):
        if self._nlp is not None:
            return
        cache_key = self._model_name
        if cache_key in _SpacyExtractor._NLP_CACHE:
            self._nlp = _SpacyExtractor._NLP_CACHE[cache_key]
            return
        try:
            import spacy
            self._nlp = spacy.load(self._model_name)
            _SpacyExtractor._NLP_CACHE[cache_key] = self._nlp
        except ImportError:
            raise ImportError(
                "spaCy is required for the 'spacy' NER backend. "
                "Install it with: pip install spacy && python -m spacy download en_core_web_sm"
            )
        except OSError:
            raise OSError(
                f"spaCy model '{self._model_name}' not found. "
                f"Download it with: python -m spacy download {self._model_name}"
            )

    def extract(self, text: str) -> Dict[str, List[str]]:
        self._load()
        doc = self._nlp(text)
        ents: Dict[str, List[str]] = defaultdict(list)
        for ent in doc.ents:
            ents[ent.label_].append(ent.text)
        return dict(ents)

    @staticmethod
    def _default_model(language: str) -> str:
        _models = {
            "en": "en_core_web_sm",
            "de": "de_core_news_sm",
            "fr": "fr_core_news_sm",
            "es": "es_core_news_sm",
            "zh": "zh_core_web_sm",
            "ja": "ja_core_news_sm",
        }
        return _models.get(language, "en_core_web_sm")


class _HFExtractor(_BaseExtractor):

    _PIPELINE_CACHE: dict = {}

    def __init__(self, model: Optional[str] = None) -> None:
        self._model_name = model or "dslim/bert-base-NER"
        self._pipe = None

    def _load(self):
        if self._pipe is not None:
            return
        cache_key = self._model_name
        if cache_key in _HFExtractor._PIPELINE_CACHE:
            self._pipe = _HFExtractor._PIPELINE_CACHE[cache_key]
            return
        try:
            from transformers import pipeline
            self._pipe = pipeline(
                "ner",
                model=self._model_name,
                aggregation_strategy="simple",
            )
            _HFExtractor._PIPELINE_CACHE[cache_key] = self._pipe
        except ImportError:
            raise ImportError(
                "transformers is required for the 'hf' NER backend. "
                "Install it with: pip install transformers"
            )

    def extract(self, text: str) -> Dict[str, List[str]]:
        self._load()
        results = self._pipe(text)
        ents: Dict[str, List[str]] = defaultdict(list)
        for item in results:
            label = item.get("entity_group", item.get("entity", "MISC"))
            # Normalize B-/I- prefixes
            label = re.sub(r"^[BI]-", "", label)
            ents[label].append(item["word"])
        return dict(ents)


class _RegexExtractor(_BaseExtractor):
    """
    Lightweight regex-based extractor.
    Not as accurate as spaCy/HF but has zero extra dependencies.
    Detects: dates, numbers, capitalized sequences (likely proper nouns).
    """

    _DATE_RE = re.compile(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2}|"
        r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|"
        r"\d{4})\b",
        re.IGNORECASE,
    )
    _NUM_RE = re.compile(r"\b\d[\d,\.]*%?\b")
    _PROPER_RE = re.compile(r"\b(?:[A-Z][a-z]+\s){1,3}[A-Z][a-z]+\b")

    def extract(self, text: str) -> Dict[str, List[str]]:
        ents: Dict[str, List[str]] = {}
        dates = self._DATE_RE.findall(text)
        if dates:
            ents["DATE"] = dates
        nums = self._NUM_RE.findall(text)
        if nums:
            ents["CARDINAL"] = nums
        propers = self._PROPER_RE.findall(text)
        if propers:
            ents["PERSON_OR_ORG"] = propers
        return ents
