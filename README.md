# RelAgent

RelAgent is a research-grade pipeline for **molecular relationship grounding**: given `(SMILES, caption)`, it predicts an instance-level grounded relation graph.

---

## Overview

![RelAgent Pipeline](figure/relagent.png)

RelAgent combines:

- **Entity Extraction (EE)** from captions
- **Localization verification (`V_LOC`)** with semantic + RDKit checks
- **Relationship evidence verification (`V_REL`)** via ontology/RDKit context
- **Best-of-N selection** for robust final graph prediction

Released default selector is `verifier_score`; ablation/debug selectors (`first`, `majority_voting`, `random`) are also supported.

---

## Installation

Core dependencies (evaluation, prompt building, testing):

```bash
pip install -r requirements.txt
```

Optional stacks:

```bash
pip install -r requirements-inference.txt   # vLLM inference
pip install -r requirements-train.txt       # LoRA/SFT training
```

---

## Model Access

- A Hugging Face account with access to Llama 3.1 models is required for full inference/training.
- Expected checkpoint IDs:
  - `Anya-RB-Chen/MolAgent-EE-Llama-3.1-8B-Instruct-SFT`
  - `Anya-RB-Chen/MolAgent-REL-Llama-3.1-8B-Instruct-SFT`
- If those are unavailable, pass local model paths via `--ee_model` / `--rel_model`.

---

## Quick Start

### End-to-end inference

```bash
python run_baseline.py --run_e2e \
  --smiles "c1ccccc1" \
  --caption "Benzene ring" \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --n_ee_samples 16 \
  --e2e_policy verifier_score \
  --e2e_out outputs/example/graph.json
```

### Checkpoint-based EE/REL split

```bash
python run_baseline.py --run_e2e \
  --smiles "c1ccccc1" \
  --caption "Benzene ring" \
  --ee_model Anya-RB-Chen/MolAgent-EE-Llama-3.1-8B-Instruct-SFT \
  --rel_model Anya-RB-Chen/MolAgent-REL-Llama-3.1-8B-Instruct-SFT
```

---

## Prompt Building (BoN Slot Aligned)

```bash
python run_baseline.py \
  --test_data data/molground/molground_test.json \
  --ee_outputs path/to/ee_outputs.json \
  --build_prompts_only \
  --prompts_out outputs/prompts.json \
  --verifier_log_out outputs/verifier_diagnostics.json
```

`prompts.json` preserves candidate slots (`null` included) and records `valid_prompt_indices` for exact BoN alignment.

Use `--dynamic_sparql` to force per-pair template-instantiated SPARQL.  
Default behavior uses cached relationship dictionaries for speed with RDKit fallback.

---

## Evaluation

```bash
python run_baseline.py \
  --test_data data/molground/molground_test.json \
  --rel_outputs path/to/rel_outputs.json \
  --output_dir outputs/eval \
  --policy verifier_score
```

Available policies:

```text
first, majority_voting, random, verifier_score, most_relation_retrieved,
least_failed_localization, longest_relationship_pairs, similarity_based
```

`similarity_based` expects external `similarity_scores` metadata; otherwise it falls back to verifier-driven ranking.

---

## Training (LoRA/SFT)

Place SFT files in `data/sft/`:

- `ee_sft_train.json`, `ee_sft_val.json`
- `rel_sft_train.json`, `rel_sft_val.json`

Each file is a JSON list of `{instruction, input, output}` records.

```bash
# EE
python scripts/train_sft.py --config configs/train_ee_llama31_8b_lora.yaml --seed 42

# REL
python scripts/train_sft.py --config configs/train_rel_llama31_8b_lora.yaml --seed 42
```

Push adapter checkpoints:

```bash
python scripts/train_sft.py --config configs/train_ee_llama31_8b_lora.yaml --push_to_hub
```

---

## Data And Runtime Paths

- Included sample/test file: `data/molground/molground_test.json`
- Optional ontology resources:
  - `data/molgenie/molgenie_all_mols.pkl`
  - `data/molgenie/molgenie_all_nodes_dict.pkl`
- Environment overrides:
  - `RELAGENT_DATA_DIR`
  - `RELAGENT_OUTPUT_DIR`

---

## Quality Checks

```bash
pytest tests/
```

Synthetic smoke run:

```bash
python scripts/generate_synthetic_outputs.py --max_samples 10 --out_dir outputs/synthetic
python run_baseline.py --test_data data/molground/molground_test.json --rel_outputs outputs/synthetic/rel_outputs.json --output_dir outputs/synthetic/run
```

---

## Repository Structure

```text
run_baseline.py              CLI for e2e, prompt building, evaluation
relagent/verifiers.py        V_LOC and V_REL implementations
relagent/selection.py        BoN and ablation selectors
relagent/pipeline.py         EE -> verifier -> REL orchestration
relagent/ontology.py         MolSubOnto context construction
relagent/MolSubOnto.py       RDF graph and SPARQL helpers
scripts/train_sft.py         LoRA SFT entrypoint
configs/                     Training configs
tests/                       Regression tests
```

---

## Citation

If you use RelAgent or MolGround, please cite the accompanying Bioinformatics paper.