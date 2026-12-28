# SIREN

SIREN ranks small molecules for an RNA target using its sequence and ligand
SMILES. It combines RiNALMo, ChemBERTa and Mordred features without requiring
an RNA structure or docking.

## Installation

For TAR reproduction, use Linux x86_64 with Python 3.10.20 and an NVIDIA GPU.
The [reference environment](docs/constraints-linux-py310.txt) uses PyTorch 2.9.1
with CUDA 12.8. Run these commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install pip==26.1.2
python -m pip install -r requirements.txt -c docs/constraints-linux-py310.txt
python -m pip check
```

The first run downloads RiNALMo and ChemBERTa from Hugging Face.
Use `--offline` once both models are cached.

## Quick start


```bash
python predict.py \
  --rna GGGGGCUUCGCCUCUGGCCCAGCCCUC \
  --ligands examples/ligands.csv \
  --output results/cmyc_demo.csv \
  --device auto
```

### Python API

```python
from SIREN import SIRENPredictor

with SIRENPredictor(device="auto") as predictor:
    predictions = predictor.predict(
        rna_sequence="GGGGGCUUCGCCUCUGGCCCAGCCCUC",
        ligand_file="examples/ligands.csv",
        top_k=100,
    )

print(predictions.head())
```

Run the standalone example with `python examples/predict_api.py`.

## Input and output

Supply an RNA sequence of up to 1,024 nucleotides and a CSV or TSV file
with a `Smiles` column. The optional `Name` column identifies each compound.

```csv
Name,Smiles
ethanol,CCO
caffeine,Cn1c(=O)c2c(ncn2C)n(C)c1=O
```

SIREN returns the top 100 compounds by default. `Input_Index` gives the
zero-based row in the input file. Failed rows are listed in a separate
`*_failed` file.

| Option | Purpose |
| --- | --- |
| `--top-k K` or `--all` | Return K compounds or the full ranking |
| `--smiles-column`, `--name-column` | Specify custom input headers |
| `--protonation-column` | Specify a column of protonated SMILES |
| `--device` | Select `auto`, `cuda`, `cpu` or `mps` |
| `--num-cpu` | Set the number of Mordred workers |
| `--overwrite` | Replace existing output files |

Run `python predict.py --help` for all options.

## Reproduce the TAR benchmarks

The [datasets](dataset/README.md) include the full and property-matched
optimized HIV-1 TAR libraries. On a CUDA machine, run both benchmarks with
the bundled `Protonated_SMILES` column selected automatically.

```bash
python reproduce_tar.py --dataset both --output results/tar
```

Use `--dataset full` or `--dataset optimized` to run one library.
The script saves ranked compounds, failed rows and a metrics CSV in the
output directory. Use a new directory for each run.

## License

Copyright (C) 2026 Wonkyeong Jang, Woong-Hee Shin, and Korea University College of Medicine.

SIREN is licensed under the [Academic Non-Commercial License](LICENSE) for
non-commercial academic, educational, and research use only. Commercial use is
prohibited without prior written permission from the copyright holders.
See [dataset sources](dataset/README.md) for third-party data and attribution.
