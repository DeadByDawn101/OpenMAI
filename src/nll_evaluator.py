"""NLLEvaluator — Loss-based evaluation suite.

Microsoft uses NLL (negative log-likelihood) instead of accuracy-based
evals for day-to-day development because:
1. Fast (no generation needed)
2. Robust to formatting issues
3. No judge model needed
4. Smooth signal for optimization

Author: RavenX LLC / @DeadByDawn101
Reference: MAI-Thinking-1, Section 2.3
"""
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class NLLEvaluator:
    """Loss-based evaluation suite."""

    def __init__(self, eval_paths: dict):
        """
        eval_paths: {"category_name": "path/to/eval.jsonl", ...}
        """
        self.eval_paths = eval_paths

    def evaluate(self, model, tokenizer) -> dict:
        """Run NLL evaluation across all categories."""
        import mlx.core as mx
        import mlx.nn as nn

        results = {}
        for category, path in self.eval_paths.items():
            total_loss = 0
            count = 0
            with open(path) as f:
                for line in f:
                    item = json.loads(line)
                    text = " ".join(m.get("content", "") for m in item.get("messages", []))
                    tokens = mx.array(tokenizer.encode(text)[:1024])[None]
                    if tokens.shape[1] < 4:
                        continue
                    logits = model(tokens[:, :-1])
                    loss = mx.mean(nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="none"))
                    total_loss += loss.item()
                    count += 1
            results[category] = total_loss / max(count, 1)

        # Microsoft's weighted aggregate (adapted for our domains)
        weights = {
            "security": 0.35,
            "coding": 0.20,
            "reasoning": 0.20,
            "tool_calling": 0.15,
            "general": 0.10,
        }
        weighted = sum(
            results.get(k, 0) * w
            for k, w in weights.items()
            if k in results
        )
        results["weighted_aggregate"] = weighted
        return results
