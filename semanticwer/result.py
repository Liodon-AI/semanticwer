"""
Result containers for SemanticWER components.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Dict, List, Optional, Tuple


@dataclass
class LexicalResult:
    """Output from the Lexical module."""
    wer: float                  # Word Error Rate [0, ∞)
    cer: float                  # Character Error Rate [0, ∞)
    insertions: int
    deletions: int
    substitutions: int
    num_ref_words: int
    alignment: Optional[List[Tuple[str, str, str]]] = None  # (op, ref_tok, hyp_tok)

    @property
    def error(self) -> float:
        """Normalized error in [0, 1] (clamped WER)."""
        return min(self.wer, 1.0)


@dataclass
class EntityResult:
    """Output from the Entity module."""
    precision: float            # Entity precision [0, 1]
    recall: float               # Entity recall [0, 1]
    f1: float                   # Entity F1 [0, 1]
    critical_loss: float        # Fraction of critical entities missed [0, 1]
    ref_entities: Dict[str, List[str]] = field(default_factory=dict)
    hyp_entities: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def error(self) -> float:
        """Entity error = 1 - F1."""
        return 1.0 - self.f1


@dataclass
class SemanticResult:
    """Output from the Semantic similarity module."""
    cosine_similarity: float    # [-1, 1]; higher = more similar
    model_name: str = ""

    @property
    def error(self) -> float:
        """Semantic error = 1 - normalized similarity."""
        return 1.0 - max(0.0, self.cosine_similarity)


@dataclass
class TaskResult:
    """Output from the Task utility module."""
    score: Optional[float]      # Task success [0, 1]; None if no task_fn
    delta: Optional[float]      # Score difference vs reference self-eval

    @property
    def error(self) -> float:
        """Task error = 1 - score (or 0 if no task)."""
        if self.score is None:
            return 0.0
        return 1.0 - max(0.0, min(1.0, self.score))


@dataclass
class SemanticWERResult:
    """
    Full result from a SemanticWER computation.

    Attributes:
        score:      Composite SemanticWER score [0, 1]. Lower = better.
        weights:    (w1, w2, w3, w4) used for this computation.
        lexical:    LexicalResult breakdown.
        entity:     EntityResult breakdown.
        semantic:   SemanticResult breakdown.
        task:       TaskResult breakdown.
        reference:  Reference transcript (single sample) or None for aggregates.
        hypothesis: Hypothesis transcript (single sample) or None for aggregates.
    """
    score: float
    weights: Tuple[float, float, float, float]
    lexical: LexicalResult
    entity: EntityResult
    semantic: SemanticResult
    task: TaskResult
    reference: Optional[str] = None
    hypothesis: Optional[str] = None

    # --- Convenience properties ---

    @property
    def wer(self) -> float:
        return self.lexical.wer

    @property
    def cer(self) -> float:
        return self.lexical.cer

    @property
    def entity_f1(self) -> float:
        return self.entity.f1

    @property
    def entity_recall(self) -> float:
        return self.entity.recall

    @property
    def semantic_sim(self) -> float:
        return self.semantic.cosine_similarity

    @property
    def task_score(self) -> Optional[float]:
        return self.task.score

    # --- Display ---

    def summary(self) -> str:
        w1, w2, w3, w4 = self.weights
        lines = [
            "=" * 52,
            "  SemanticWER Result",
            "=" * 52,
            f"  Composite Score  : {self.score:.4f}  (lower = better)",
            "-" * 52,
            f"  [L] Lexical      : WER={self.lexical.wer:.4f}  CER={self.lexical.cer:.4f}  (w={w1:.2f})",
            f"  [E] Entity       : F1={self.entity.f1:.4f}  Recall={self.entity.recall:.4f}  (w={w2:.2f})",
            f"  [S] Semantic     : Sim={self.semantic.cosine_similarity:.4f}  (w={w3:.2f})",
        ]
        if self.task.score is not None:
            lines.append(f"  [T] Task         : Score={self.task.score:.4f}  (w={w4:.2f})")
        else:
            lines.append(f"  [T] Task         : N/A  (w={w4:.2f})")
        lines.append("=" * 52)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"SemanticWERResult(score={self.score:.4f}, wer={self.wer:.4f}, "
            f"entity_f1={self.entity_f1:.4f}, semantic_sim={self.semantic_sim:.4f})"
        )

    def to_dict(self) -> Dict:
        return {
            "score": self.score,
            "weights": list(self.weights),
            "lexical": {
                "wer": self.lexical.wer,
                "cer": self.lexical.cer,
                "insertions": self.lexical.insertions,
                "deletions": self.lexical.deletions,
                "substitutions": self.lexical.substitutions,
            },
            "entity": {
                "precision": self.entity.precision,
                "recall": self.entity.recall,
                "f1": self.entity.f1,
                "critical_loss": self.entity.critical_loss,
            },
            "semantic": {
                "cosine_similarity": self.semantic.cosine_similarity,
                "model": self.semantic.model_name,
            },
            "task": {
                "score": self.task.score,
                "delta": self.task.delta,
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    # --- Aggregation ---

    @classmethod
    def aggregate(cls, results: List["SemanticWERResult"]) -> "SemanticWERResult":
        """Average a list of results into a single aggregate result."""
        if not results:
            raise ValueError("Cannot aggregate empty list of results.")

        avg = lambda fn: mean(fn(r) for r in results)

        agg_lex = LexicalResult(
            wer=avg(lambda r: r.lexical.wer),
            cer=avg(lambda r: r.lexical.cer),
            insertions=sum(r.lexical.insertions for r in results),
            deletions=sum(r.lexical.deletions for r in results),
            substitutions=sum(r.lexical.substitutions for r in results),
            num_ref_words=sum(r.lexical.num_ref_words for r in results),
            alignment=None,
        )
        agg_ent = EntityResult(
            precision=avg(lambda r: r.entity.precision),
            recall=avg(lambda r: r.entity.recall),
            f1=avg(lambda r: r.entity.f1),
            critical_loss=avg(lambda r: r.entity.critical_loss),
        )
        agg_sem = SemanticResult(
            cosine_similarity=avg(lambda r: r.semantic.cosine_similarity),
            model_name=results[0].semantic.model_name,
        )
        task_scores = [r.task.score for r in results if r.task.score is not None]
        agg_task = TaskResult(
            score=mean(task_scores) if task_scores else None,
            delta=None,
        )

        return cls(
            score=avg(lambda r: r.score),
            weights=results[0].weights,
            lexical=agg_lex,
            entity=agg_ent,
            semantic=agg_sem,
            task=agg_task,
            reference=None,
            hypothesis=None,
        )
