"""SelfDistiller — Self-distillation within training.

Microsoft: model generates N solutions, verifier scores, best becomes training target.
RavenX: GRAM multi-trajectory (best-of-N) + ravenx-memory self-training loop.
OpenMAI: combined approach.

Author: RavenX LLC / @DeadByDawn101
"""
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class SelfDistiller:
    """Generate training data from model's own best outputs."""

    def __init__(self, model, tokenizer, n_samples: int = 5):
        self.model = model
        self.tokenizer = tokenizer
        self.n_samples = n_samples

    def distill(self, prompts: list, scorer=None, output_path: str = "distilled.jsonl") -> int:
        """Generate N responses per prompt, keep the best.

        Microsoft: RL reward model scores solutions.
        RavenX: GRAM stochastic guidance + LPRM scoring.
        OpenMAI: pluggable scorer (reward model, loss-based, or custom).
        """
        if scorer is None:
            scorer = self._loss_scorer

        pairs = []
        for prompt in prompts:
            candidates = []
            for _ in range(self.n_samples):
                response = self._generate(prompt)
                score = scorer(prompt, response)
                candidates.append((score, response))

            # Keep best
            candidates.sort(key=lambda x: x[0], reverse=True)
            best = candidates[0][1]

            pairs.append({"messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": best},
            ]})

        with open(output_path, "w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")

        logger.info(f"Distilled {len(pairs)} examples from {len(prompts)} prompts × {self.n_samples} samples")
        return len(pairs)

    def _generate(self, prompt: str) -> str:
        """Generate a single response."""
        from mlx_lm import generate
        return generate(self.model, self.tokenizer, prompt=prompt, max_tokens=2048)

    def _loss_scorer(self, prompt: str, response: str) -> float:
        """Default scorer: negative loss (higher = better)."""
        import mlx.core as mx
        import mlx.nn as nn
        tokens = mx.array(self.tokenizer.encode(prompt + response)[:2048])[None]
        logits = self.model(tokens[:, :-1])
        loss = mx.mean(nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="none"))
        return -loss.item()  # Negative loss = higher is better
