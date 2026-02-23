"""
Tests for SemanticWER.
Run with: pytest tests/ -v
"""

import pytest
from semanticwer import SemanticWER, SemanticWERResult
from semanticwer.modules.lexical import LexicalModule
from semanticwer.modules.entity import EntityModule, _RegexExtractor
from semanticwer.modules.semantic import SemanticModule
from semanticwer.modules.task import TaskModule
from semanticwer.result import LexicalResult, EntityResult, SemanticResult, TaskResult


# ============================================================
# Fixtures
# ============================================================

PERFECT_PAIR = ("the cat sat on the mat", "the cat sat on the mat")
NEAR_PAIR = ("the cat sat on the mat", "the cat sat on a mat")
BROKEN_PAIR = (
    "schedule a meeting with John Smith at 3pm tomorrow",
    "schedule a meeting with Tom Jones at 9am yesterday",
)
EMPTY_PAIR = ("", "")


# ============================================================
# Lexical Module
# ============================================================

class TestLexicalModule:

    def setup_method(self):
        self.module = LexicalModule()

    def test_perfect_match(self):
        r = self.module.compute(*PERFECT_PAIR)
        assert r.wer == pytest.approx(0.0)
        assert r.cer == pytest.approx(0.0)
        assert r.substitutions == 0
        assert r.insertions == 0
        assert r.deletions == 0

    def test_single_substitution(self):
        r = self.module.compute("hello world", "hello there")
        assert r.substitutions == 1
        assert r.wer == pytest.approx(1 / 2)

    def test_insertion(self):
        r = self.module.compute("hello", "hello beautiful")
        assert r.insertions == 1

    def test_deletion(self):
        r = self.module.compute("hello beautiful world", "hello world")
        assert r.deletions == 1

    def test_wer_range(self):
        r = self.module.compute("a b c", "x y z")
        assert r.wer == pytest.approx(1.0)

    def test_case_insensitive(self):
        r = self.module.compute("Hello World", "hello world")
        assert r.wer == pytest.approx(0.0)

    def test_punctuation_ignored(self):
        r = self.module.compute("hello, world!", "hello world")
        assert r.wer == pytest.approx(0.0)

    def test_cer_computed(self):
        r = self.module.compute("abc", "axc")
        assert r.cer == pytest.approx(1 / 3)

    def test_error_property(self):
        r = self.module.compute("a b c d e", "x y z a b")
        # error is clamped WER
        assert 0.0 <= r.error <= 1.0

    def test_alignment_returned_when_requested(self):
        module = LexicalModule(return_alignment=True)
        r = module.compute("hello world", "hello there")
        assert r.alignment is not None
        assert any(op == "S" for op, _, _ in r.alignment)


# ============================================================
# Entity Module
# ============================================================

class TestEntityModuleRegex:

    def setup_method(self):
        self.module = EntityModule(backend="regex")

    def test_perfect_entity_preservation(self):
        ref = "Meeting on 2024-01-15 with 100 attendees"
        r = self.module.compute(ref, ref)
        assert r.f1 == pytest.approx(1.0)

    def test_entity_loss(self):
        ref = "The event was on 2024-01-15"
        hyp = "The event was on some day"
        r = self.module.compute(ref, hyp)
        # Hypothesis loses the date entity
        assert r.recall < 1.0

    def test_no_entities_returns_perfect(self):
        r = self.module.compute("hello world", "hi earth")
        # No entities detected → both sets empty → f1=1.0
        assert r.f1 == pytest.approx(1.0)

    def test_error_property(self):
        r = self.module.compute("meeting at 3pm", "meeting at 9am")
        assert 0.0 <= r.error <= 1.0

    def test_null_backend_perfect(self):
        module = EntityModule(backend="none")
        r = module.compute(*BROKEN_PAIR)
        assert r.f1 == pytest.approx(1.0)
        assert r.error == pytest.approx(0.0)


# ============================================================
# Semantic Module
# ============================================================

class TestSemanticModule:

    def setup_method(self):
        # Use Jaccard fallback (no sentence-transformers needed for unit tests)
        self.module = SemanticModule.__new__(SemanticModule)
        self.module.model_name = "jaccard_fallback"
        self.module._model = None
        self.module._use_sbert = False

    def test_identical_texts(self):
        sim = SemanticModule._jaccard_similarity(*PERFECT_PAIR)
        assert sim == pytest.approx(1.0)

    def test_completely_different(self):
        sim = SemanticModule._jaccard_similarity("abc def", "xyz uvw")
        assert sim == pytest.approx(0.0)

    def test_partial_overlap(self):
        sim = SemanticModule._jaccard_similarity("a b c", "a b d")
        assert 0.0 < sim < 1.0

    def test_empty_strings(self):
        sim = SemanticModule._jaccard_similarity("", "")
        assert sim == pytest.approx(1.0)

    def test_error_property(self):
        r = SemanticResult(cosine_similarity=0.8)
        assert r.error == pytest.approx(0.2)

    def test_error_clamps_negative_similarity(self):
        r = SemanticResult(cosine_similarity=-0.5)
        assert r.error == pytest.approx(1.0)


# ============================================================
# Task Module
# ============================================================

class TestTaskModule:

    def test_no_task_fn_returns_none(self):
        module = TaskModule()
        r = module.compute("ref", "hyp")
        assert r.score is None
        assert r.error == pytest.approx(0.0)

    def test_perfect_task(self):
        module = TaskModule(task_fn=lambda ref, hyp: 1.0)
        r = module.compute("ref", "hyp")
        assert r.score == pytest.approx(1.0)
        assert r.error == pytest.approx(0.0)

    def test_zero_task(self):
        module = TaskModule(task_fn=lambda ref, hyp: 0.0 if hyp != ref else 1.0)
        r = module.compute("ref", "different hyp")
        assert r.error == pytest.approx(1.0)

    def test_exception_fallback(self):
        def bad_fn(ref, hyp):
            raise RuntimeError("oops")

        module = TaskModule(task_fn=bad_fn)
        import warnings
        with warnings.catch_warnings(record=True):
            r = module.compute("ref", "hyp")
        assert r.score is not None

    def test_f1_adapter_perfect(self):
        fn = TaskModule.f1_token_adapter()
        score = fn("hello world foo", "hello world foo")
        assert score == pytest.approx(1.0)

    def test_f1_adapter_no_overlap(self):
        fn = TaskModule.f1_token_adapter()
        score = fn("abc def", "xyz uvw")
        assert score == pytest.approx(0.0)


# ============================================================
# SemanticWER (integration)
# ============================================================

class TestSemanticWERIntegration:
    """Integration tests using the regex NER backend + Jaccard semantic."""

    def _make_metric(self, **kwargs):
        defaults = dict(ner_backend="regex")
        defaults.update(kwargs)
        m = SemanticWER(**defaults)
        # Monkey-patch semantic module to use Jaccard (no torch deps needed)
        m._semantic._sbert_similarity = lambda r, h: SemanticModule._jaccard_similarity(r, h)
        m._semantic._use_sbert = False
        return m

    def test_perfect_match_score(self):
        metric = self._make_metric()
        result = metric(*PERFECT_PAIR)
        assert result.score == pytest.approx(0.0, abs=0.01)

    def test_result_is_semanticwerresult(self):
        metric = self._make_metric()
        r = metric(*PERFECT_PAIR)
        assert isinstance(r, SemanticWERResult)

    def test_score_range(self):
        metric = self._make_metric()
        r = metric(*NEAR_PAIR)
        assert 0.0 <= r.score <= 1.0

    def test_broken_pair_higher_than_near(self):
        metric = self._make_metric()
        r_near = metric(*NEAR_PAIR)
        r_broken = metric(*BROKEN_PAIR)
        assert r_broken.score > r_near.score

    def test_batch_scoring(self):
        metric = self._make_metric()
        refs = [PERFECT_PAIR[0], NEAR_PAIR[0]]
        hyps = [PERFECT_PAIR[1], NEAR_PAIR[1]]
        result = metric(refs, hyps)
        assert isinstance(result, SemanticWERResult)
        assert 0.0 <= result.score <= 1.0

    def test_hf_style_compute(self):
        metric = self._make_metric()
        result = metric.compute(
            predictions=[NEAR_PAIR[1]],
            references=[NEAR_PAIR[0]],
        )
        assert isinstance(result, SemanticWERResult)

    def test_update_and_aggregate(self):
        metric = self._make_metric()
        metric.update(*PERFECT_PAIR)
        metric.update(*NEAR_PAIR)
        result = metric.aggregate()
        assert isinstance(result, SemanticWERResult)

    def test_reset_clears_buffer(self):
        metric = self._make_metric()
        metric.update(*PERFECT_PAIR)
        metric.reset()
        with pytest.raises(RuntimeError):
            metric.aggregate()

    def test_weight_redistribution_without_task(self):
        metric = self._make_metric(weights=(0.3, 0.2, 0.3, 0.2))
        result = metric(*PERFECT_PAIR)
        # Should not raise even though task_fn is None
        assert result.score is not None

    def test_with_task_fn(self):
        metric = self._make_metric(
            weights=(0.25, 0.25, 0.25, 0.25),
            task_fn=lambda ref, hyp: 1.0 if ref == hyp else 0.5,
        )
        r = metric(*NEAR_PAIR)
        assert r.task_score is not None

    def test_convenience_properties(self):
        metric = self._make_metric()
        r = metric(*NEAR_PAIR)
        assert hasattr(r, "wer")
        assert hasattr(r, "cer")
        assert hasattr(r, "entity_f1")
        assert hasattr(r, "semantic_sim")

    def test_to_dict(self):
        metric = self._make_metric()
        r = metric(*NEAR_PAIR)
        d = r.to_dict()
        assert "score" in d
        assert "lexical" in d
        assert "entity" in d
        assert "semantic" in d
        assert "task" in d

    def test_to_json(self):
        import json
        metric = self._make_metric()
        r = metric(*NEAR_PAIR)
        parsed = json.loads(r.to_json())
        assert parsed["score"] == pytest.approx(r.score, abs=1e-6)

    def test_summary_string(self):
        metric = self._make_metric()
        r = metric(*NEAR_PAIR)
        s = r.summary()
        assert "SemanticWER" in s
        assert "WER" in s

    def test_invalid_weights_raises(self):
        with pytest.raises(ValueError):
            SemanticWER(weights=(0.5, 0.5, 0.5, 0.5))

    def test_wrong_weights_length_raises(self):
        with pytest.raises(ValueError):
            SemanticWER(weights=(0.5, 0.5))

    def test_negative_weight_raises(self):
        with pytest.raises(ValueError):
            SemanticWER(weights=(-0.1, 0.4, 0.4, 0.3))

    def test_mismatched_lengths_raises(self):
        metric = self._make_metric()
        with pytest.raises(ValueError):
            metric(["a", "b"], ["x"])


# ============================================================
# Result Aggregation
# ============================================================

class TestAggregation:

    def _make_result(self, score: float) -> SemanticWERResult:
        return SemanticWERResult(
            score=score,
            weights=(0.3, 0.2, 0.3, 0.2),
            lexical=LexicalResult(wer=score, cer=score, insertions=0, deletions=0, substitutions=0, num_ref_words=5),
            entity=EntityResult(precision=1-score, recall=1-score, f1=1-score, critical_loss=score),
            semantic=SemanticResult(cosine_similarity=1-score),
            task=TaskResult(score=1-score, delta=score),
        )

    def test_aggregate_averages_score(self):
        results = [self._make_result(0.0), self._make_result(0.4)]
        agg = SemanticWERResult.aggregate(results)
        assert agg.score == pytest.approx(0.2)

    def test_aggregate_empty_raises(self):
        with pytest.raises(ValueError):
            SemanticWERResult.aggregate([])
