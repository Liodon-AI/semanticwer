"""
Task Utility Module
====================
Measures downstream task performance delta caused by
transcription errors — the "game-changer" component.

The user provides a task_fn(reference, hypothesis) -> float in [0, 1]
that returns a task success score. SemanticWER wraps this to:
  1. Evaluate the hypothesis on the task
  2. Evaluate the reference on the task (as a ceiling)
  3. Return normalized delta

Built-in task adapters (convenience factories):
  - TaskModule.qa_adapter(qa_fn)           : QA answer matching
  - TaskModule.rouge_adapter()             : ROUGE-L delta
  - TaskModule.llm_judge_adapter(client)   : LLM-as-judge
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional

from ..result import TaskResult


class TaskModule:

    def __init__(self, task_fn: Optional[Callable[[str, str], float]] = None) -> None:
        self.task_fn = task_fn

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def compute(
        self,
        reference: str,
        hypothesis: str,
        task_fn: Optional[Callable[[str, str], float]] = None,
    ) -> TaskResult:
        fn = task_fn or self.task_fn
        if fn is None:
            return TaskResult(score=None, delta=None)

        try:
            hyp_score = float(fn(reference, hypothesis))
        except Exception as exc:
            warnings.warn(
                f"task_fn raised an exception: {exc}. "
                "Falling back to task score of 0.0.",
                RuntimeWarning,
                stacklevel=3,
            )
            hyp_score = 0.0

        # Evaluate reference against itself as a ceiling
        try:
            ref_score = float(fn(reference, reference))
        except Exception:
            ref_score = 1.0

        # Normalize delta relative to ceiling
        delta = ref_score - hyp_score
        # Normalize score to [0, 1] using ceiling
        normalized = hyp_score / max(ref_score, 1e-9)

        return TaskResult(score=float(normalized), delta=float(delta))

    # ------------------------------------------------------------------
    # Built-in task adapters (factory methods)
    # ------------------------------------------------------------------

    @staticmethod
    def rouge_adapter(rouge_type: str = "rougeL") -> Callable[[str, str], float]:
        """
        Returns a task_fn that computes ROUGE score.

        Requires: pip install rouge-score

        Usage::

            from semanticwer import SemanticWER
            from semanticwer.modules.task import TaskModule

            metric = SemanticWER(
                task_fn=TaskModule.rouge_adapter("rougeL"),
                weights=(0.25, 0.25, 0.25, 0.25),
            )
        """
        try:
            from rouge_score import rouge_scorer  # type: ignore
        except ImportError:
            raise ImportError(
                "rouge-score is required for the ROUGE adapter. "
                "Install it with: pip install rouge-score"
            )

        scorer = rouge_scorer.RougeScorer([rouge_type], use_stemmer=True)

        def _fn(reference: str, hypothesis: str) -> float:
            scores = scorer.score(reference, hypothesis)
            return scores[rouge_type].fmeasure

        return _fn

    @staticmethod
    def qa_adapter(
        qa_fn: Callable[[str], str],
        answer_match_fn: Optional[Callable[[str, str], float]] = None,
    ) -> Callable[[str, str], float]:
        """
        Returns a task_fn for QA evaluation.

        Args:
            qa_fn: A callable that takes a question/transcript and returns
                   the model's answer string.
            answer_match_fn: Optional scorer(ref_answer, hyp_answer) -> float.
                             Defaults to exact match (binary).

        Usage::

            def my_qa(transcript):
                # your LLM call here
                return llm.answer(question="What was discussed?", context=transcript)

            task_fn = TaskModule.qa_adapter(my_qa)
            metric = SemanticWER(task_fn=task_fn, weights=(0.25, 0.25, 0.25, 0.25))
        """
        def _default_match(ref_ans: str, hyp_ans: str) -> float:
            return 1.0 if ref_ans.strip().lower() == hyp_ans.strip().lower() else 0.0

        match_fn = answer_match_fn or _default_match

        def _fn(reference: str, hypothesis: str) -> float:
            ref_answer = qa_fn(reference)
            hyp_answer = qa_fn(hypothesis)
            return match_fn(ref_answer, hyp_answer)

        return _fn

    @staticmethod
    def llm_judge_adapter(
        judge_fn: Callable[[str, str], float],
    ) -> Callable[[str, str], float]:
        """
        Returns a task_fn that uses an LLM as a judge.

        Args:
            judge_fn: Callable(reference, hypothesis) -> float in [0, 1]
                      that uses an LLM to score semantic equivalence
                      or task success.

        Usage::

            import anthropic

            client = anthropic.Anthropic()

            def judge(ref, hyp):
                resp = client.messages.create(
                    model="claude-3-5-haiku-20241022",
                    max_tokens=10,
                    messages=[{
                        "role": "user",
                        "content": f"Score semantic similarity 0-1:\\nREF: {ref}\\nHYP: {hyp}\\nRespond with only a float."
                    }]
                )
                return float(resp.content[0].text.strip())

            metric = SemanticWER(
                task_fn=TaskModule.llm_judge_adapter(judge),
                weights=(0.2, 0.2, 0.3, 0.3),
            )
        """
        return judge_fn

    @staticmethod
    def f1_token_adapter() -> Callable[[str, str], float]:
        """
        Token-level F1 score adapter — common in SQuAD-style QA evaluation.
        No extra dependencies required.
        """
        def _fn(reference: str, hypothesis: str) -> float:
            ref_tokens = set(reference.lower().split())
            hyp_tokens = set(hypothesis.lower().split())
            if not ref_tokens and not hyp_tokens:
                return 1.0
            common = ref_tokens & hyp_tokens
            if not common:
                return 0.0
            precision = len(common) / len(hyp_tokens)
            recall = len(common) / len(ref_tokens)
            return 2 * precision * recall / (precision + recall)

        return _fn
