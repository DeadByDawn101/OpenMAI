"""ScalingLadder — Multi-scale ablation framework.

Train the same architecture at multiple scales to validate
that improvements persist with increasing compute.

Microsoft's approach:
  L12 (365M) → L18 (760M) → L24 (1.5B) → L30 (2.6B) → ...
  Same tokens-per-parameter ratio at each scale.

Our adaptation for Apple Silicon:
  Small (100M) → Medium (500M) → Large (1B) → XL (3B)
  Each trained on MLX with same data ratio.

Author: RavenX LLC / @DeadByDawn101
"""
from dataclasses import dataclass


@dataclass
class LadderRung:
    name: str
    active_params: str
    total_params: str
    layers: int
    hidden_dim: int
    tokens_per_param: int = 200


MICROSOFT_LADDER = [
    LadderRung("L12", "365M", "3.9B", 12, 1024),
    LadderRung("L18", "760M", "13B", 18, 1536),
    LadderRung("L24", "1.5B", "30B", 24, 2048),
    LadderRung("L30", "2.6B", "58B", 30, 2560),
    LadderRung("L36", "4.0B", "100B", 36, 3072),
    LadderRung("L42", "6.1B", "159B", 42, 3584),
    LadderRung("L66", "21.7B", "615B", 66, 5632),
    LadderRung("L78", "35.6B", "1015B", 78, 6656),
]

APPLE_SILICON_LADDER = [
    LadderRung("XS", "50M", "50M", 6, 512, 100),
    LadderRung("S", "200M", "200M", 12, 768, 150),
    LadderRung("M", "500M", "500M", 18, 1024, 200),
    LadderRung("L", "1B", "1B", 24, 1536, 200),
    LadderRung("XL", "3B", "3B", 30, 2048, 200),
    LadderRung("MoE-S", "3B", "35B", 30, 2048, 200),
]
