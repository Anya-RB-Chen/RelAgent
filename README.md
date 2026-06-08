# RelAgent

RelAgent is a standalone repository for molecular relationship grounding from `(SMILES, caption)` to an instance-level graph.

## Method Summary

```mermaid
flowchart LR
  inputData[SMILESAndCaption] --> eeAgent[EntityExtractor]
  eeAgent --> bonPool[BoNCandidates]
  bonPool --> vLoc[VerifierLoc]
  vLoc --> vRel[VerifierRel]
  vRel --> relAgent[RelationshipReasoner]
  relAgent --> selector[OutputSelector]
  selector --> outputGraph[GroundedGraph]
```

Paper symbols and released implementation mapping:

- `V_LOC` (paper formalism): verifier over localized candidates.
- `V_LOC` (released code): semantic mention check + RDKit validity + RDKit localization filter/scoring in `relagent/verifiers.py`.
- `V_REL` (paper formalism): verifier over relation candidates.
- `V_REL` (released code): relationship-context coverage scorer built from ontology/RDKit evidence in `relagent/verifiers.py`.

Released default selector is `verifier_score` (combined verifier signal). Ablation/debug selectors (`first`, `majority_voting`, `random`) are retained.

## Installation

Core install (evaluation, prompt building, tests):

```bash
pip install -r requirements.txt
```

Optional installs:

```bash
pip install -r requirements-inference.txt   # vLLM inference
pip install -r requirements-train.txt       # LoRA training
```

## Prerequisites For Model Inference

- Hugging Face account with access to Llama 3.1 models.
- For checkpoint-based inference, expected model IDs:
  - `Anya-RB-Chen/MolAgent-EE-Llama-3.1-8B-Instruct-SFT`
  - `Anya-RB-Chen/MolAgent-REL-Llama-3.1-8B-Instruct-SFT`
- If those IDs are not yet published, pass local model paths with `--ee_model` and `--rel_model`.

## Quick Start

Run end-to-end (BoN default path):

```bash
python run_baseline.py --run_e2e \
  --smiles "c1ccccc1" \
  --caption "Benzene ring" \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --n_ee_samples 16 \
  --e2e_policy verifier_score \
  --e2e_out outputs/example/graph.json
```

Use dedicated EE/REL checkpoints:

```bash
python run_baseline.py --run_e2e \
  --smiles "c1ccccc1" \
  --caption "Benzene ring" \
  --ee_model Anya-RB-Chen/MolAgent-EE-Llama-3.1-8B-Instruct-SFT \
  --rel_model Anya-RB-Chen/MolAgent-REL-Llama-3.1-8B-Instruct-SFT
```

## Prompt Building (BoN-Slot Aligned)

```bash
python run_baseline.py \
  --test_data data/molground/molground_test.json \
  --ee_outputs path/to/ee_outputs.json \
  --build_prompts_only \
  --prompts_out outputs/prompts.json \
  --verifier_log_out outputs/verifier_diagnostics.json
```

`prompts.json` preserves BoN candidate slots (including `null` prompts) and includes `valid_prompt_indices` so REL outputs can be mapped back without index drift.

Use `--dynamic_sparql` for per-pair template-instantiated SPARQL. Default behavior uses cached relationship dictionaries for speed and falls back to RDKit topology when ontology resources are unavailable.

## Evaluation

```bash
python run_baseline.py \
  --test_data data/molground/molground_test.json \
  --rel_outputs path/to/rel_outputs.json \
  --output_dir outputs/eval \
  --policy verifier_score
```

Selection policies:

```text
first, majority_voting, random, verifier_score, most_relation_retrieved,
least_failed_localization, longest_relationship_pairs, similarity_based
```

Note: `similarity_based` requires external `similarity_scores` metadata in `rel_outputs`; otherwise it falls back to verifier-driven ranking.

## Training

Put SFT files in `data/sft/`:

- `ee_sft_train.json`, `ee_sft_val.json`
- `rel_sft_train.json`, `rel_sft_val.json`

Each file is a JSON list of `{instruction, input, output}` records.

Train EE:

```bash
python scripts/train_sft.py --config configs/train_ee_llama31_8b_lora.yaml --seed 42
```

Train REL:

```bash
python scripts/train_sft.py --config configs/train_rel_llama31_8b_lora.yaml --seed 42
```

Push adapter checkpoints:

```bash
python scripts/train_sft.py --config configs/train_ee_llama31_8b_lora.yaml --push_to_hub
```

## Data And Paths

- Included example/test data: `data/molground/molground_test.json`.
- Optional ontology resources:
  - `data/molgenie/molgenie_all_mols.pkl`
  - `data/molgenie/molgenie_all_nodes_dict.pkl`
- Environment overrides:
  - `RELAGENT_DATA_DIR`
  - `RELAGENT_OUTPUT_DIR`

## Testing

```bash
pytest tests/
```

Synthetic smoke test:

```bash
python scripts/generate_synthetic_outputs.py --max_samples 10 --out_dir outputs/synthetic
python run_baseline.py --test_data data/molground/molground_test.json --rel_outputs outputs/synthetic/rel_outputs.json --output_dir outputs/synthetic/run
```

## Repository Layout

```text
run_baseline.py              CLI for e2e, prompt building, and evaluation
relagent/verifiers.py        V_LOC and V_REL implementations
relagent/selection.py        Best-of-N and ablation selection policies
relagent/pipeline.py         EE -> verifier -> REL orchestration
relagent/ontology.py         MolSubOnto context building
relagent/MolSubOnto.py       RDF graph and SPARQL helpers
scripts/train_sft.py         LoRA SFT entrypoint
configs/                     Training configs
tests/                       Regression tests
```

## Citation

If you use RelAgent or MolGround, please cite the accompanying Bioinformatics paper.