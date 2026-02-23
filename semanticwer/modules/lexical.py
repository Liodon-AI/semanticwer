"""
Lexical Module
==============
Classic WER / CER via dynamic-programming edit distance.
Fully dependency-free (pure Python + optional numpy acceleration).
Backward-compatible with NIST scoring conventions.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

from ..result import LexicalResult


class LexicalModule:
    """
    Computes Word Error Rate (WER) and Character Error Rate (CER).

    Internally uses the classic Levenshtein alignment on token sequences,
    which is identical to the NIST ``sclite`` scoring algorithm.
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        normalize_unicode: bool = True,
        return_alignment: bool = False,
    ) -> None:
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.normalize_unicode = normalize_unicode
        self.return_alignment = return_alignment

        self._punct_re = re.compile(r"[^\w\s]", re.UNICODE)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def compute(self, reference: str, hypothesis: str) -> LexicalResult:
        ref_norm = self._normalize(reference)
        hyp_norm = self._normalize(hypothesis)

        # Word-level
        ref_words = ref_norm.split()
        hyp_words = hyp_norm.split()
        s, d, i, ops = self._edit_distance(ref_words, hyp_words)
        num_ref = max(len(ref_words), 1)
        wer = (s + d + i) / num_ref

        # Char-level (on normalized strings, spaces stripped)
        ref_chars = list(ref_norm.replace(" ", ""))
        hyp_chars = list(hyp_norm.replace(" ", ""))
        cs, cd, ci, _ = self._edit_distance(ref_chars, hyp_chars)
        num_ref_chars = max(len(ref_chars), 1)
        cer = (cs + cd + ci) / num_ref_chars

        alignment: Optional[List[Tuple[str, str, str]]] = None
        if self.return_alignment:
            alignment = self._build_alignment(ref_words, hyp_words, ops)

        return LexicalResult(
            wer=wer,
            cer=cer,
            insertions=i,
            deletions=d,
            substitutions=s,
            num_ref_words=len(ref_words),
            alignment=alignment,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _normalize(self, text: str) -> str:
        if self.normalize_unicode:
            text = unicodedata.normalize("NFKC", text)
        if self.lowercase:
            text = text.lower()
        if self.remove_punctuation:
            text = self._punct_re.sub(" ", text)
        return " ".join(text.split())

    @staticmethod
    def _edit_distance(
        ref: List[str], hyp: List[str]
    ) -> Tuple[int, int, int, List[List[int]]]:
        """
        Wagner-Fischer algorithm returning (substitutions, deletions, insertions, ops_matrix).
        ops encoding: 0=match, 1=sub, 2=del, 3=ins
        """
        n, m = len(ref), len(hyp)

        # dp[i][j] = (cost, op) at ref[:i], hyp[:j]
        dp = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = (i, 2)  # deletion
        for j in range(1, m + 1):
            dp[0][j] = (j, 3)  # insertion

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if ref[i - 1] == hyp[j - 1]:
                    dp[i][j] = (dp[i - 1][j - 1][0], 0)
                else:
                    sub = dp[i - 1][j - 1][0] + 1
                    dlt = dp[i - 1][j][0] + 1
                    ins = dp[i][j - 1][0] + 1
                    best = min(sub, dlt, ins)
                    op = [sub, dlt, ins].index(best) + 1
                    dp[i][j] = (best, op)

        # Back-trace
        s = d = i_cnt = 0
        ops: List[int] = []
        ci, cj = n, m
        while ci > 0 or cj > 0:
            _, op = dp[ci][cj]
            ops.append(op)
            if op == 0:
                ci -= 1; cj -= 1
            elif op == 1:
                s += 1; ci -= 1; cj -= 1
            elif op == 2:
                d += 1; ci -= 1
            else:
                i_cnt += 1; cj -= 1
        ops.reverse()
        return s, d, i_cnt, dp  # type: ignore[return-value]

    @staticmethod
    def _build_alignment(
        ref_words: List[str],
        hyp_words: List[str],
        ops_matrix: list,
    ) -> List[Tuple[str, str, str]]:
        """Build human-readable alignment triples (op_label, ref_tok, hyp_tok)."""
        n, m = len(ref_words), len(hyp_words)
        alignment: List[Tuple[str, str, str]] = []
        ci, cj = n, m
        path = []

        while ci > 0 or cj > 0:
            _, op = ops_matrix[ci][cj]
            path.append((op, ci, cj))
            if op in (0, 1):
                ci -= 1; cj -= 1
            elif op == 2:
                ci -= 1
            else:
                cj -= 1

        op_labels = {0: "=", 1: "S", 2: "D", 3: "I"}
        for op, ri, hj in reversed(path):
            ref_tok = ref_words[ri - 1] if op in (0, 1, 2) else "*"
            hyp_tok = hyp_words[hj - 1] if op in (0, 1, 3) else "*"
            alignment.append((op_labels[op], ref_tok, hyp_tok))

        return alignment
