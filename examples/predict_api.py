"""Run with python examples/predict_api.py from a source checkout."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from SIREN import SIRENPredictor


def main():
    with SIRENPredictor(device="auto", chemberta_batch_size=16) as predictor:
        result = predictor.predict(
            "GGGAGACCAGCUUAACCUCUGGUC",
            ROOT / "examples" / "ligands.csv",
            output_path=ROOT / "results" / "api.csv",
            batch_size=16,
            chunk_size=16,
            top_k=100,
        )
    print(result)


if __name__ == "__main__":
    main()
