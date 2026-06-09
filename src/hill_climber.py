"""HillClimber — Core optimization loop for continuous model improvement.

Based on Microsoft's MAI-Thinking-1 hill-climbing machine concept.
Extended with granular model-level techniques from RavenX.

The hill-climbing machine treats model development as an empirical
optimization loop: measure → identify gap → fix → repeat.

Author: RavenX LLC / @DeadByDawn101
Reference: MAI-Thinking-1 Technical Report (Microsoft AI, 2026)
"""
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ClimbResult:
    """Result of a single climb step."""
    step: int
    val_loss: float
    train_loss: float
    efficiency_gain: float = 0.0
    elapsed_seconds: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass
class ClimbHistory:
    """Full history of a hill-climbing run."""
    results: list = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_step: int = 0

    def record(self, result: ClimbResult):
        self.results.append(result)
        if result.val_loss < self.best_val_loss:
            self.best_val_loss = result.val_loss
            self.best_step = result.step

    def to_jsonl(self, path: str):
        with open(path, "w") as f:
            for r in self.results:
                f.write(json.dumps({
                    "step": r.step,
                    "val_loss": r.val_loss,
                    "train_loss": r.train_loss,
                    "eg": r.efficiency_gain,
                    "time": r.elapsed_seconds,
                }) + "\n")


class HillClimber:
    """The Hill-Climbing Machine.

    Microsoft's insight: sustained log-linear improvement requires treating
    model development as a system-level optimization problem.

    Our extension: operate at BOTH system-level AND model-level.

    Usage:
        climber = HillClimber(base_model="Qwen/Qwen3.6-35B-A3B")
        result = climber.climb(RLClimb(domain="security", ...))
        print(f"Best val loss: {climber.history.best_val_loss}")
    """

    def __init__(
        self,
        base_model: str,
        framework: str = "mlx",
        adapter_path: Optional[str] = None,
        output_dir: str = "climbs",
    ):
        self.base_model = base_model
        self.framework = framework
        self.adapter_path = adapter_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history = ClimbHistory()
        self.round_num = 0

    def climb(self, climb_config) -> ClimbResult:
        """Execute a single climb (training round).

        Microsoft approach: domain-specific RL climbs
        RavenX approach: progressive data-additive rounds
        OpenMAI: both patterns supported
        """
        self.round_num += 1
        logger.info(f"Starting climb round {self.round_num}: {climb_config.domain}")
        start = time.time()

        # Train
        if self.framework == "mlx":
            result = self._climb_mlx(climb_config)
        elif self.framework == "pytorch":
            result = self._climb_pytorch(climb_config)
        else:
            raise ValueError(f"Unknown framework: {self.framework}")

        result.elapsed_seconds = time.time() - start
        self.history.record(result)

        logger.info(
            f"Round {self.round_num}: val_loss={result.val_loss:.4f} "
            f"(best={self.history.best_val_loss:.4f} @ step {self.history.best_step})"
        )
        return result

    def _climb_mlx(self, config) -> ClimbResult:
        """Execute climb using MLX (Apple Silicon)."""
        import subprocess
        cmd = [
            "python3", "-m", "mlx_lm", "lora",
            "--model", self.base_model,
            "--data", config.data_path,
            "--train",
            "--batch-size", str(config.batch_size),
            "--num-layers", str(config.num_layers),
            "--iters", str(config.max_steps),
            "--learning-rate", str(config.lr),
            "--max-seq-length", str(config.max_seq_length),
            "--grad-checkpoint",
            "--clear-cache-threshold", "0.5",
            "--steps-per-eval", str(config.eval_interval),
        ]
        if self.adapter_path:
            cmd.extend(["--resume-adapter-file", f"{self.adapter_path}/adapters.safetensors"])
            cmd.extend(["--adapter-path", self.adapter_path])
        else:
            adapter_dir = str(self.output_dir / f"round_{self.round_num}")
            cmd.extend(["--adapter-path", adapter_dir])
            self.adapter_path = adapter_dir

        proc = subprocess.run(cmd, capture_output=True, text=True)
        # Parse val loss from output
        val_loss = self._parse_val_loss(proc.stdout + proc.stderr)
        train_loss = self._parse_train_loss(proc.stdout + proc.stderr)

        return ClimbResult(
            step=self.round_num,
            val_loss=val_loss,
            train_loss=train_loss,
        )

    def _climb_pytorch(self, config) -> ClimbResult:
        """Execute climb using PyTorch (NVIDIA GPUs)."""
        raise NotImplementedError("PyTorch climb coming soon")

    def _parse_val_loss(self, output: str) -> float:
        import re
        matches = re.findall(r"Val loss (\d+\.\d+)", output)
        return float(matches[-1]) if matches else float("inf")

    def _parse_train_loss(self, output: str) -> float:
        import re
        matches = re.findall(r"Train loss (\d+\.\d+)", output)
        return float(matches[-1]) if matches else float("inf")

    def progressive_climb(self, climb_configs: list) -> ClimbHistory:
        """Run progressive climbs (RavenX method).

        Each round adds data and resumes from previous adapter.
        Microsoft: separate specialists then consolidate.
        RavenX: progressive rounds, single model.
        """
        for config in climb_configs:
            self.climb(config)
        return self.history
