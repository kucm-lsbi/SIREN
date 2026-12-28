"""Lightweight output validation, also used before model initialization."""

from pathlib import Path


def output_paths(output_path, ligand_file=None, overwrite=False):
    output = Path(output_path)
    if output.suffix.lower() not in {".csv", ".tsv"}:
        raise ValueError("Output must be .csv or .tsv.")
    failed = output.with_name(output.stem + "_failed" + output.suffix)
    if ligand_file is not None:
        source = Path(ligand_file).resolve()
        if source in {output.resolve(), failed.resolve()}:
            raise ValueError("Prediction and failure outputs must differ from the ligand input.")
    for path in (output, failed):
        if path.exists() and (path.is_dir() or not overwrite):
            raise FileExistsError(
                f"Output already exists: {path}. Use overwrite=True / --overwrite for files."
            )
    return output, failed
