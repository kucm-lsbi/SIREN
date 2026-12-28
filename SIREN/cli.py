"""CLI entry point; --help does not import inference dependencies."""

import argparse
import os
from pathlib import Path

from . import __version__
from ._paths import output_paths


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="SIREN: select top-ranked molecules for an RNA target"
    )
    parser.add_argument("--version", action="version", version=f"SIREN {__version__}")
    parser.add_argument(
        "--rna", required=True, help="RNA sequence (A/C/G/U/N; T is converted to U)"
    )
    parser.add_argument("--ligands", required=True, type=Path, help="CSV/TSV with a SMILES column")
    parser.add_argument("--output", default="SIREN_top_hits.csv", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--top-k", type=positive_int, default=100, help="Select the top K valid rows (default: 100)"
    )
    selection.add_argument("--all", action="store_true", help="Return the complete ranked library")
    parser.add_argument(
        "--include-scores", action="store_true", help="Export the sigmoid scores used for ranking"
    )
    parser.add_argument(
        "--protonation-column",
        help="Column of recorded pH 7.4 states (e.g. Protonated_SMILES) to check against generated candidates",
    )
    parser.add_argument("--smiles-column", default="Smiles")
    parser.add_argument(
        "--name-column", default="Name", help="Compound ID column; absent default uses row index"
    )
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--chunk-size", type=positive_int, default=4096)
    parser.add_argument("--num-cpu", type=positive_int, default=1, help="Mordred worker processes")
    parser.add_argument(
        "--chemberta-batch-size",
        type=positive_int,
        default=64,
        help="Reduce if encoder runs out of memory",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, mps, cpu")
    parser.add_argument("--checkpoint", type=Path, help="Alternative SIREN .pt checkpoint")
    parser.add_argument(
        "--mordred-preprocessor",
        type=Path,
        help="Alternative .npz (or trusted legacy .joblib) artifact",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use cached Hugging Face models only"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing prediction/failure files"
    )
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    if not args.ligands.is_file():
        parser.error(f"Ligand input not found: {args.ligands}")
    try:
        output_paths(args.output, args.ligands, args.overwrite)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    from .prediction import SIRENPredictor
    from .preprocessing import SIRENPreprocessor, normalize_rna_sequence

    try:
        normalize_rna_sequence(args.rna)
        SIRENPreprocessor._resolve_file_columns(
            args.ligands, args.smiles_column, args.name_column, args.protonation_column
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    options = dict(
        device=args.device, num_cpu=args.num_cpu, chemberta_batch_size=args.chemberta_batch_size
    )
    if args.checkpoint is not None:
        options["checkpoint_path"] = args.checkpoint
    if args.mordred_preprocessor is not None:
        options["mordred_preprocessor_path"] = args.mordred_preprocessor
    with SIRENPredictor(**options) as predictor:
        predictions = predictor.predict(
            args.rna,
            args.ligands,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            output_path=args.output,
            smiles_column=args.smiles_column,
            name_column=args.name_column,
            protonation_column=args.protonation_column,
            show_progress=not args.no_progress,
            overwrite=args.overwrite,
            top_k=None if args.all else args.top_k,
            include_scores=args.include_scores,
        )
    print("\nTop-ranked molecules")
    print(predictions.head(10).to_string(index=False))
