"""
SemanticWER: Meaning-Aware ASR Evaluation Toolkit
Core metric class with torchmetrics-style API.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:
    torch = None
try:
    from torch import Tensor
except ImportError:
    Tensor = None

from .modules.lexical import LexicalModule
from .modules.entity import EntityModule
from .modules.semantic import SemanticModule
from .modules.task import TaskModule
from .result import SemanticWERResult


_DEFAULT_WEIGHTS = (0.3, 0.2, 0.3, 0.2)


class SemanticWER:
    """
    SemanticWER — Evaluation framework for speech-to-LLM systems.

    Computes a composite score from four components:
        SemanticWER = w1·L + w2·E + w3·S + w4·T

    Where:
        L = Lexical error (WER / CER)
        E = Entity preservation error
        S = Embedding semantic distance (1 - similarity)
        T = Task utility delta (optional)

    Lower is better (error-based framing, consistent with WER).

    Args:
        weights: Tuple of (w1, w2, w3, w4) summing to 1.0.
                 If task_fn is None, w4 is redistributed proportionally.
        ner_backend: NER backend to use. One of "spacy", "hf", "none".
        embedding_model: SentenceTransformer model name or path.
        task_fn: Optional callable (reference, hypothesis) -> float in [0,1]
                 where 1.0 means perfect task success.
        device: Torch device string ("cpu", "cuda", etc.).
        language: ISO 639-1 language code (default "en").

    Example::

        from semanticwer import SemanticWER

        metric = SemanticWER(weights=(0.3, 0.2, 0.3, 0.2))
        result = metric("the cat sat on the mat", "the cat sat on a mat")
        print(result.score)         # composite score
        print(result.wer)           # classic WER
        print(result.entity_score)  # entity preservation
        print(result.semantic_sim)  # embedding similarity
    """

    def __init__(
        self,
        weights: Tuple[float, float, float, float] = _DEFAULT_WEIGHTS,
        ner_backend: str = "spacy",
        embedding_model: str = "all-MiniLM-L6-v2",
        task_fn: Optional[Callable[[str, str], float]] = None,
        device: Optional[str] = None,
        language: str = "en",
    ) -> None:
        if len(weights) != 4:
            raise ValueError("`weights` must be a tuple of exactly 4 floats.")
        if abs(sum(weights) - 1.0) > 1e-4:
            raise ValueError(f"`weights` must sum to 1.0, got {sum(weights):.4f}.")
        if any(w < 0 for w in weights):
            raise ValueError("All weights must be non-negative.")

        self.weights = weights
        self.task_fn = task_fn
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.language = language

        # Lazily initialized modules
        self._lexical = LexicalModule()
        self._entity = EntityModule(backend=ner_backend, language=language)
        self._semantic = SemanticModule(model_name=embedding_model, device=self.device)
        self._task = TaskModule(task_fn=task_fn)

        # Accumulation state (for batch / dataset-level scoring)
        self._reset()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __call__(
        self,
        references: Union[str, List[str]],
        hypotheses: Union[str, List[str]],
        task_fn: Optional[Callable[[str, str], float]] = None,
    ) -> "SemanticWERResult":
        """Compute SemanticWER for one or more reference/hypothesis pairs."""
        if isinstance(references, str):
            references = [references]
        if isinstance(hypotheses, str):
            hypotheses = [hypotheses]
        if len(references) != len(hypotheses):
            raise ValueError("references and hypotheses must have the same length.")

        task_fn = task_fn or self.task_fn
        results = [
            self._compute_single(ref, hyp, task_fn)
            for ref, hyp in zip(references, hypotheses)
        ]

        if len(results) == 1:
            return results[0]

        return SemanticWERResult.aggregate(results)

    def compute(
        self,
        predictions: List[str],
        references: List[str],
        **kwargs,
    ) -> "SemanticWERResult":
        """HuggingFace evaluate-style API."""
        return self.__call__(references=references, hypotheses=predictions, **kwargs)

    def update(
        self,
        references: Union[str, List[str]],
        hypotheses: Union[str, List[str]],
    ) -> None:
        """Accumulate samples for later aggregation (torchmetrics-style)."""
        if isinstance(references, str):
            references = [references]
        if isinstance(hypotheses, str):
            hypotheses = [hypotheses]
        for ref, hyp in zip(references, hypotheses):
            self._buffer.append((ref, hyp))

    def aggregate(self) -> "SemanticWERResult":
        """Compute aggregated metric over all accumulated samples."""
        if not self._buffer:
            raise RuntimeError("No samples accumulated. Call .update() first.")
        refs, hyps = zip(*self._buffer)
        result = self.__call__(list(refs), list(hyps))
        self._reset()
        return result

    def reset(self) -> None:
        """Clear accumulated state."""
        self._reset()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _reset(self) -> None:
        self._buffer: List[Tuple[str, str]] = []

    def _compute_single(
        self,
        reference: str,
        hypothesis: str,
        task_fn: Optional[Callable],
    ) -> "SemanticWERResult":
        w1, w2, w3, w4 = self._resolve_weights(task_fn)

        # --- Lexical ---
        lex = self._lexical.compute(reference, hypothesis)

        # --- Entity ---
        ent = self._entity.compute(reference, hypothesis)

        # --- Semantic ---
        sem = self._semantic.compute(reference, hypothesis)

        # --- Task ---
        task = self._task.compute(reference, hypothesis, task_fn)

        # Composite score (error space: lower = better)
        score = (
            w1 * lex.error
            + w2 * ent.error
            + w3 * sem.error
            + w4 * task.error
        )

        return SemanticWERResult(
            score=float(score),
            weights=(w1, w2, w3, w4),
            lexical=lex,
            entity=ent,
            semantic=sem,
            task=task,
            reference=reference,
            hypothesis=hypothesis,
        )

    def _resolve_weights(
        self, task_fn: Optional[Callable]
    ) -> Tuple[float, float, float, float]:
        w1, w2, w3, w4 = self.weights
        if task_fn is None and w4 > 0:
            # Redistribute w4 proportionally among the other three
            total = w1 + w2 + w3
            if total == 0:
                return (1 / 3, 1 / 3, 1 / 3, 0.0)
            factor = 1.0 / total
            return (w1 * factor, w2 * factor, w3 * factor, 0.0)
        return (w1, w2, w3, w4)

    def __repr__(self) -> str:
        return (
            f"SemanticWER(weights={self.weights}, "
            f"device='{self.device}', language='{self.language}')"
        )
