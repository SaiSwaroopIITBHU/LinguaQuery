# LinguaQuery — Natural Language to SQL with Fine-Tuned Gemma-2b-it

Instruction fine-tuned `google/gemma-2b-it` for natural language to SQL query generation, using QLoRA on a single T4 GPU (Kaggle). Trained on 20,000 samples from the `b-mc2/sql-create-context` dataset, achieving **94.6% execution accuracy** on a held-out 1,950-sample test set — up from a 61.2% zero-shot baseline on a matched subset.

## Overview

Given a table schema and a natural language question, the model generates a SQL query that correctly answers it. Unlike string-matching against reference queries, correctness here is measured by **execution accuracy** — the generated SQL is run against a real SQLite database built from the schema, and its result set is compared to the ground-truth query's result set. This avoids penalizing valid alternate phrasings of the same query.

**Example**

```
Schema:    CREATE TABLE head (age INTEGER)
Question:  How many heads of the departments are older than 56?
Generated: SELECT COUNT(*) FROM head WHERE age > 56
```

## Method

| Component | Choice |
|---|---|
| Base model | `google/gemma-2b-it` (2.5B params) |
| Fine-tuning method | QLoRA (4-bit NF4 quantization + LoRA adapters) |
| LoRA rank / alpha | r=16, alpha=32 |
| LoRA target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (all linear layers, not attention-only) |
| Trainable parameters | 19.6M / 2.53B total (**0.78%**) |
| Training framework | `transformers`, `peft`, `trl` (SFTTrainer), `bitsandbytes` |
| Hardware | Single Nvidia T4 (Kaggle, 16GB VRAM) |
| Optimizer | `paged_adamw_8bit` |
| Training data | 20,000 samples (shuffled, seeded) from `b-mc2/sql-create-context` |
| Sequence packing | Enabled, max length 512 |
| Epochs | 1 |
| Final training loss | 0.78 |
| Training time | ~4.2 hours |

### Why QLoRA

Full fine-tuning of a 2.5B parameter model would require storing gradients and optimizer state for every parameter — well beyond what a single T4's 16GB VRAM can hold. QLoRA makes fine-tuning feasible on this hardware through two combined techniques:

**1. 4-bit quantization of the frozen base model.** The pretrained Gemma weights are loaded in **NF4 (NormalFloat4)** precision rather than the usual fp16/bf16, cutting the base model's memory footprint roughly 4x. NF4 is a quantization scheme designed specifically for normally-distributed pretrained weights, so it retains more information than a naive 4-bit float format at the same bit width. **Double quantization** was also enabled, which additionally quantizes the quantization constants themselves for a further small memory saving. Critically, the base model stays **frozen** throughout training — it is never updated, only read from during the forward pass.

**2. LoRA (Low-Rank Adaptation) adapters for the trainable parameters.** Rather than updating the full weight matrix of a linear layer, LoRA injects a pair of small trainable matrices (rank `r=16` here) whose product forms a low-rank update added to the frozen weight at inference/training time. Only these small adapter matrices receive gradients and optimizer state — in this project, **19.6M trainable parameters versus 2.53B total (0.78%)**. This is what makes both the memory footprint and the checkpoint size dramatically smaller than full fine-tuning: the saved adapter is only a few tens of megabytes, versus multiple gigabytes for a full fine-tuned checkpoint.

**Why target all linear layers, not just attention.** The original LoRA paper primarily adapted attention projections (`q_proj`, `v_proj`). This project instead targets all seven linear layer types per decoder block — attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP (`gate_proj`, `up_proj`, `down_proj`). This is now common practice for QLoRA fine-tunes, since a meaningful share of a transformer's representational capacity lives in the MLP blocks; restricting adaptation to attention alone tends to under-fit tasks like this one that require learning a fairly specific output structure (valid SQL syntax) rather than just adjusting what the model attends to.

**Net effect.** The combination of a frozen 4-bit base plus small trainable rank-16 adapters means gradient computation and optimizer state only need to be held for ~20M parameters instead of 2.5B, while the forward pass still benefits from the full pretrained model's knowledge. This is what made training on a free-tier single T4 GPU practical at all — full-precision full fine-tuning of a model this size is not feasible on that hardware.

### Prompt format

Each training example was converted from the dataset's `{question, context, answer}` fields into Gemma's native chat template:

```
<start_of_turn>user
Given the following SQL schema:
{context}

Write a SQL query for: {question}<end_of_turn>
<start_of_turn>model
{answer}<end_of_turn>
```

Using Gemma's actual `<start_of_turn>`/`<end_of_turn>` tokens (rather than a generic instruction format) was important — this is the format the base model's instruction-tuning already expects, and mismatched formatting is a common cause of degraded fine-tune quality.

## Results

### Execution accuracy

| Model | Test set | Accuracy |
|---|---|---|
| Base Gemma-2b-it (zero-shot) | 100-sample subset | 61.2% (60/98) |
| **Fine-tuned Gemma-2b-it (LoRA)** | *same* 100-sample subset | **92.9% (91/98)** |
| **Fine-tuned Gemma-2b-it (LoRA)** | Full 1,950-sample held-out set | **94.6% (1845/1950)** |

The baseline and fine-tuned models were evaluated on the identical 100-sample subset for a fair paired comparison. Fine-tuning improved execution accuracy by **+31.6 percentage points** on that shared subset. Samples where the schema itself failed to parse into a valid SQLite table were excluded from both denominators (50/2000 on the full set).

Notably, the zero-shot baseline was already non-trivial (61.2%), suggesting Gemma-2b-it's pretraining already encodes meaningful SQL competency. Fine-tuning appears to have **sharpened an existing but inconsistent capability** rather than teaching SQL generation from scratch — a more precise framing than "the base model couldn't do this at all."

### Error analysis

Manual review of failures on the 100-sample evaluation found that **~70% of errors followed a single pattern**: the model omitted `COUNT()` aggregation on questions phrased as "how many X" or "what size/count," instead returning the bare column.

```
Q:    How many overs bowled for muttiah muralitharan?
GT:   SELECT COUNT(overs_bowled) FROM table_15700367_6 WHERE name = "Muttiah Muralitharan"
Pred: SELECT overs_bowled FROM table_15700367_6 WHERE name = "Muttiah Muralitharan"
```

Notably, at least one observed case showed the *ground truth* omitting `COUNT()` on an equivalently-phrased "how many" question — suggesting this failure mode is partly attributable to **inconsistent aggregate labeling in the source dataset** rather than being purely a model deficiency. This is flagged as a known limitation rather than something addressed by longer training, since more epochs on inconsistently labeled data would risk reinforcing the inconsistency rather than resolving it.

## Evaluation methodology

Execution accuracy was computed by:
1. Building an in-memory SQLite database from each test example's `CREATE TABLE` schema
2. Running both the ground-truth SQL and the model-generated SQL against that database
3. Comparing the returned result sets (not raw SQL strings) — this correctly treats syntactically different but semantically equivalent queries (e.g. differing column qualification) as matches

## Limitations

- **COUNT-aggregation inconsistency**: see error analysis above; the dominant failure mode.
- **Single-table schemas only**: `sql-create-context` does not include multi-table JOIN scenarios, so the model's JOIN capability is untested and likely weaker than its single-table performance.
- **Greedy decoding only**: evaluation used `do_sample=False`; sampling-based generation or beam search was not explored and could shift results.
- **1 epoch**: training was capped at 1 epoch to fit within a single Kaggle GPU session (~9 hour limit); additional epochs were not tested and might yield further gains or overfitting — untested either way.
- **Dataset scale**: trained on 20k of the available ~78k samples in the source dataset, due to Kaggle's free-tier weekly GPU quota constraints.

## What I'd do with more compute/time

- Train on the full ~78k sample dataset rather than a 20k subset
- Evaluate multi-epoch runs with a validation-loss-based early stopping criterion
- Extend evaluation to multi-table JOIN queries using a different source dataset
- Run a comparison against a larger closed-source model (e.g. GPT-4o-mini) on the same test set to contextualize where a small fine-tuned model sits relative to frontier models
- Targeted upsampling of "how many"-style questions to directly address the identified COUNT-aggregation failure mode

## Tech stack

`transformers` · `peft` · `trl` · `bitsandbytes` · `torch` · `datasets` · SQLite

## Dataset

[`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) — natural language question, table schema, and SQL answer triples, derived from WikiSQL and Spider.
