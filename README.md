# OpenMAI 🧗‍♂️ Open Hill-Climbing Machine

**Open-source implementation of Microsoft's Hill-Climbing Machine methodology for progressive model improvement.**

> Based on [MAI-Thinking-1 Technical Report](https://microsoft.ai/pdf/mai-thinking-1.pdf) (Microsoft AI, 2026). Adapted for Apple Silicon + MLX. Extended with granular model-level techniques from [RavenX](https://github.com/DeadByDawn101/ravenx-os).

## What Is This?

Microsoft published a 100+ page technical report describing how they built MAI-Thinking-1 (35B active / 1T total MoE). The core insight isn't the model — it's the **Hill-Climbing Machine**: a systematic process for continuous model improvement.

**OpenMAI extracts, open-sources, and extends these methods so anyone can build a hill-climbing machine on their own hardware.**

## Microsoft's Method vs. Ours — Side by Side

| Dimension | MAI-Thinking-1 (Microsoft) | RavenX (Ours) | OpenMAI (Combined) |
|-----------|---------------------------|----------------|-------------------|
| **Scale** | 35B active / 1T total, 512 experts | 35B / 3B active, 64 experts | Any MoE scale |
| **Training** | From scratch, 8K GB200 GPUs | LoRA fine-tune, 1 MacBook | Both paths supported |
| **Data** | 30T tokens, no synthetic | 745K examples, distillation | Flexible data pipeline |
| **RL Approach** | Domain-specific climbs (STEM → Agentic → Helpfulness) | Progressive rounds (12 rounds, data-additive) | Combined: rounds + climbs |
| **Specialist Training** | Separate specialists then consolidation | Single model, progressive | Both patterns |
| **Distillation** | None (learned from scratch) | GRAM + OpenMythos distillation | Optional distillation |
| **Evaluation** | NLL-based internal benchmarks | Val loss tracking per round | NLL + val loss + EG metrics |
| **Granularity** | System-level optimization | Model-level + harness-level | Both levels |
| **Hardware** | 8K NVIDIA GB200 GPUs | Apple Silicon (M4 Max 128GB) | Apple Silicon + NVIDIA |
| **Memory** | N/A | Dual-level (model + harness) | Integrated memory |
| **Reasoning** | RL-learned CoT from scratch | GRAM width + OpenMythos depth | Combined approaches |
| **Framework** | PyTorch + custom infra | MLX + Apple ecosystem | MLX + PyTorch |

## Key Techniques (Extracted & Open-Sourced)

### 1. The Hill-Climbing Machine

Microsoft's core concept: treat model development as a **system-level optimization loop**.

```
┌──────────────────────────────────────────────┐
│           HILL-CLIMBING MACHINE              │
│                                               │
│  Data Pipeline → Training → RL Environment   │
│       ↑              ↓              ↓        │
│       │         Evaluation ← Rewards         │
│       │              ↓                        │
│       └──────── Improvements ────────────→   │
│                                               │
│  Every cycle: measure → identify gap → fix   │
│  Sustained log-linear improvement over time  │
└──────────────────────────────────────────────┘
```

**Our extension:** We operate at TWO levels — system-level (training rounds, data pipeline) AND model-level (GRAM, OpenMythos, memory). Microsoft operates primarily at system-level.

### 2. Domain-Specific RL Climbs

Microsoft trains **separate specialist models**, then consolidates:

```
BASE MODEL (pre-trained)
    ├── STEM Climb (math, science, reasoning)
    ├── Agentic Climb (coding, tool use, SWE-bench)
    └── Helpfulness Climb (safety, instruction following)
         ↓
    CONSOLIDATION → single model with all capabilities
```

**Our extension:** Progressive round-based training (12 rounds), each adding new capabilities. We don't need separate specialist training because we progressively add domain data.

### 3. Scaling Ladders

Test every architecture decision across multiple model sizes:

```python
# Microsoft's approach: train same architecture at increasing scale
LADDER = {
    "L12": {"active": "365M", "total": "3.9B"},
    "L18": {"active": "760M", "total": "13B"},
    "L24": {"active": "1.5B", "total": "30B"},
    "L30": {"active": "2.6B", "total": "58B"},
    "L36": {"active": "4.0B", "total": "100B"},
    "L42": {"active": "6.1B", "total": "159B"},
    "L66": {"active": "21.7B", "total": "615B"},
    "L78": {"active": "35.6B", "total": "1015B"},
}

# For each candidate change:
# 1. Train at L12, L18, L24 with the change
# 2. Compare scaling curve vs baseline
# 3. If EG > 1.0 at all scales → adopt
```

### 4. Efficiency Gain (EG) Metric

Measures how much more compute the baseline needs to match a candidate:

```python
def efficiency_gain(baseline_scaling_law, candidate_loss, candidate_cost):
    """
    EG > 1.0 = candidate is more efficient
    EG = 1.3 = baseline needs 30% more compute to match
    """
    baseline_cost = baseline_scaling_law.inverse(candidate_loss)
    return baseline_cost / candidate_cost
```

### 5. Interleaved MoE + Dense FFN

Microsoft alternates high-sparsity MoE layers with dense FFN layers:

```
Layer 1: Dense FFN
Layer 2: MoE (8/512 experts)
Layer 3: Dense FFN
Layer 4: MoE (8/512 experts)
...

Benefits:
- Better EGTime than MoE-every-layer
- No shared experts needed
- More hardware-efficient
```

### 6. NLL-Based Evaluation

Use loss-based metrics instead of accuracy for development:

```python
def nll_evaluate(model, eval_data):
    """
    Advantages over accuracy-based evaluation:
    - Fast (no generation needed)
    - Robust to formatting issues
    - No judge model needed
    - Smooth signal for optimization
    """
    total_loss = 0
    for batch in eval_data:
        logits = model(batch.input)
        loss = cross_entropy(logits, batch.target)
        total_loss += loss
    return total_loss / len(eval_data)
```

### 7. Self-Distillation in RL

Microsoft uses self-distillation within RL (model teaches itself):

```
Step 1: Model generates N solutions to a problem
Step 2: Verifier scores each solution
Step 3: Best solution becomes training target
Step 4: Model trains on its own best outputs
Step 5: Repeat (sustained log-linear improvement)
```

**Our parallel:** GRAM multi-trajectory (best-of-N) + self-training loop in ravenx-memory. Same concept, different implementation level.

## What We Add Beyond Microsoft

### Granularity (Model-Level Techniques)

Microsoft operates at system-level. We add model-level:

```
MICROSOFT:                          RAVENX/OPENMAI:
System-level optimization           System-level + Model-level
  ↓                                   ↓
RL climbs (thousands of steps)      Progressive rounds (12+)
  ↓                                   ↓
Single reasoning approach (CoT)     GRAM (width) + OpenMythos (depth)
  ↓                                   ↓
No memory system                    Dual-level memory (model + harness)
  ↓                                   ↓
No distillation                     GRAM best-of-N distillation
  ↓                                   ↓
8K GPU cluster                      1 MacBook (Apple Silicon)
```

### Apple Silicon Compatibility

Everything runs on MLX / Apple Silicon:

```python
# OpenMAI on Apple Silicon
import mlx.core as mx
from openmai import HillClimber, RLClimb, ScalingLadder

# Initialize the hill-climbing machine
climber = HillClimber(
    base_model="Qwen/Qwen3.6-35B-A3B",
    framework="mlx",
    device="apple_silicon",
)

# Run a domain-specific climb
stem_climb = RLClimb(
    domain="security",  # or "trading", "medical", etc.
    data_path="data/train.jsonl",
    eval_path="data/valid.jsonl",
    max_steps=1500,
    lr=3e-6,
)

result = climber.climb(stem_climb)
print(f"Val loss: {result.val_loss} | EG: {result.efficiency_gain}")
```

## Architecture

```
openmai/
├── src/
│   ├── hill_climber.py      # Core optimization loop
│   ├── rl_climb.py          # Domain-specific RL climbs
│   ├── scaling_ladder.py    # Multi-scale ablation framework
│   ├── efficiency_gain.py   # EG metric computation
│   ├── nll_evaluator.py     # Loss-based evaluation suite
│   ├── self_distill.py      # Self-distillation within RL
│   ├── specialist.py        # Domain specialist training
│   ├── consolidator.py      # Merge specialists into one model
│   └── data_pipeline.py     # Data processing and mixing
├── integrations/
│   ├── gram.py              # GRAM multi-trajectory integration
│   ├── openmythos.py        # OpenMythos depth extrapolation
│   ├── ravenx_memory.py     # Dual-level memory integration
│   └── mlx_backend.py       # Apple Silicon / MLX backend
├── docs/
│   ├── MAI-ANALYSIS.md      # Full paper analysis
│   └── COMPARISON.md        # Microsoft vs RavenX methods
└── examples/
    ├── security_climb.py    # Security domain climb
    ├── trading_climb.py     # Trading domain climb
    └── scaling_test.py      # Scaling ladder experiment
```

## Upstream Research

| Source | What We Took | License |
|--------|-------------|---------|
| [MAI-Thinking-1](https://microsoft.ai/pdf/mai-thinking-1.pdf) | Hill-climbing methodology, RL climb framework, EG metric, scaling ladders | Research paper (methods, not code) |
| [GRAM-MLX](https://github.com/DeadByDawn101/GRAM-MLX) | Multi-trajectory width scaling | MIT |
| [OpenMythos-MLX](https://github.com/DeadByDawn101/OpenMythos-MLX) | Recursive depth extrapolation | MIT |
| [ravenx-memory](https://github.com/DeadByDawn101/ravenx-memory) | Dual-level agent memory | MIT |

## Key Insight

> **Microsoft spent millions on 8K GB200 GPUs to build MAI-Thinking-1. The METHODOLOGY is what matters — and it works on a MacBook.**

The hill-climbing machine is hardware-agnostic. The RL climb concept works with LoRA fine-tuning on MLX. Scaling ladders work at small scale. EG metrics work with any training budget. Self-distillation works with GRAM's best-of-N.

**OpenMAI democratizes frontier model development methodology.**

## Contributors

Built by [**@DeadByDawn101**](https://github.com/DeadByDawn101) / **RavenX LLC**

- **Gabe Garcia** — Security TPM, 8+ years Apple, Google AI certified
- **Claude (Anthropic)** — AI pair programmer

## License

MIT

> *"We don't give up. We do what others don't and build what isn't possible."* — RavenX LLC
