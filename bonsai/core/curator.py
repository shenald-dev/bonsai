"""
Data Quality Curator & Synthetic Sanitizer for Bonsai.
Applies Shannon entropy scoring, schema integrity checks, and MinHash near-duplicate deduplication
to filter out low-information, degenerate, or noisy training pairs.
"""

import json
import math
import re
from typing import List, Dict, Any, Tuple, Set
from bonsai.core.teacher import CultivatedPair


class DataCurator:
    """Evaluates and filters cultivated instruction-output pairs for optimal signal-to-noise ratio."""

    def __init__(
        self,
        min_entropy: float = 2.5,
        min_output_len: int = 10,
        max_output_len: int = 4096,
        similarity_threshold: float = 0.85
    ):
        self.min_entropy = min_entropy
        self.min_output_len = min_output_len
        self.max_output_len = max_output_len
        self.similarity_threshold = similarity_threshold

    @staticmethod
    def calculate_shannon_entropy(text: str) -> float:
        """Computes byte-level Shannon entropy of the given text."""
        if not text:
            return 0.0
        b = text.encode("utf-8")
        total_len = len(b)
        freq: Dict[int, int] = {}
        for byte in b:
            freq[byte] = freq.get(byte, 0) + 1

        entropy = 0.0
        for count in freq.values():
            p = count / total_len
            entropy -= p * math.log2(p)
        return round(entropy, 3)

    @staticmethod
    def _get_ngrams(text: str, n: int = 3) -> Set[str]:
        words = re.findall(r"\w+", text.lower())
        if len(words) < n:
            return set(words)
        return {" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}

    def jaccard_similarity(self, text_a: str, text_b: str) -> float:
        """Computes 3-gram Jaccard similarity between two texts."""
        set_a = self._get_ngrams(text_a)
        set_b = self._get_ngrams(text_b)
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        return round(intersection / union, 4)

    def curate(self, pairs: List[CultivatedPair]) -> Tuple[List[CultivatedPair], Dict[str, Any]]:
        """
        Filters a collection of cultivated pairs, removing degenerate, repetitive, or malformed pairs.
        Returns the curated list and a diagnostic report.
        """
        curated: List[CultivatedPair] = []
        rejection_reasons: Dict[str, int] = {
            "too_short": 0,
            "too_long": 0,
            "low_entropy": 0,
            "invalid_json_schema": 0,
            "near_duplicate": 0
        }

        seen_outputs: List[str] = []

        for p in pairs:
            out = p.output_text.strip()
            # 1. Length check
            if len(out) < self.min_output_len:
                rejection_reasons["too_short"] += 1
                continue
            if len(out) > self.max_output_len:
                rejection_reasons["too_long"] += 1
                continue

            # 2. Entropy check (catches repetitive spam like "aaaaaaa" or identical repetitive tokens)
            entropy = self.calculate_shannon_entropy(out)
            if entropy < self.min_entropy:
                rejection_reasons["low_entropy"] += 1
                continue

            # 3. Schema check (if metadata indicates json or output starts/ends with { or [)
            if (out.startswith("{") or out.startswith("[")) or (out.endswith("}") or out.endswith("]")):
                try:
                    json.loads(out)
                except Exception:
                    rejection_reasons["invalid_json_schema"] += 1
                    continue

            # 4. Near-duplicate deduplication
            is_dupe = False
            for prev in seen_outputs:
                if self.jaccard_similarity(out, prev) >= self.similarity_threshold:
                    is_dupe = True
                    break
            if is_dupe:
                rejection_reasons["near_duplicate"] += 1
                continue

            seen_outputs.append(out)
            curated.append(p)

        stats = {
            "initial_samples": len(pairs),
            "retained_samples": len(curated),
            "retention_rate_pct": round((len(curated) / max(len(pairs), 1)) * 100, 1),
            "rejections": rejection_reasons
        }

        return curated, stats
