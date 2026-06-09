"""RLClimb — Domain-specific training configuration.

Microsoft trains 3 specialist climbs:
  1. STEM Climb (math, science, reasoning)
  2. Agentic Climb (coding, tool use)
  3. Helpfulness Climb (safety, instruction following)

RavenX trains progressively in 12+ rounds, each adding domain data.
OpenMAI supports both patterns.

Author: RavenX LLC / @DeadByDawn101
"""
from dataclasses import dataclass


@dataclass
class RLClimb:
    """Configuration for a single RL climb / training round."""
    domain: str = "general"  # security, trading, stem, agentic, etc.
    data_path: str = "data"
    eval_path: str = "data"
    max_steps: int = 1500
    lr: float = 3e-6
    batch_size: int = 1
    num_layers: int = 4
    max_seq_length: int = 1024
    eval_interval: int = 200

    # Microsoft's climb types
    @classmethod
    def stem(cls, data_path: str, **kwargs):
        return cls(domain="stem", data_path=data_path, lr=3e-6, max_steps=2000, **kwargs)

    @classmethod
    def agentic(cls, data_path: str, **kwargs):
        return cls(domain="agentic", data_path=data_path, lr=3e-6, max_steps=1500, **kwargs)

    @classmethod
    def helpfulness(cls, data_path: str, **kwargs):
        return cls(domain="helpfulness", data_path=data_path, lr=5e-6, max_steps=500, **kwargs)

    @classmethod
    def security(cls, data_path: str, **kwargs):
        return cls(domain="security", data_path=data_path, lr=3e-6, max_steps=1500, **kwargs)

    @classmethod
    def trading(cls, data_path: str, **kwargs):
        return cls(domain="trading", data_path=data_path, lr=3e-6, max_steps=1500, **kwargs)
