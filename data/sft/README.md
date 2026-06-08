Place SFT JSON files in this directory before running training:

- `ee_sft_train.json`
- `ee_sft_val.json`
- `rel_sft_train.json`
- `rel_sft_val.json`

Each file must contain a JSON list of records with fields:

- `instruction`
- `input`
- `output`

These files are not bundled in the public repository by default.
