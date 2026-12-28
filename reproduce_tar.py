"""Run SIREN on bundled TAR SMILES and calculate benchmark metrics."""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent
DATASETS = {"optimized": "TAR_Optimized_library_ph74.csv", "full": "TAR_ph74.csv"}
TAR = "GGCAGAUCUGAGCCUGGGAGCUCUCUGCC"


def summarize(tag, source, output):
    data = pd.read_csv(source, keep_default_na=False)
    ranked = pd.read_csv(output, sep="\t", keep_default_na=False)
    failed = pd.read_csv(output.with_name(output.stem + "_failed.tsv"), sep="\t",
                         keep_default_na=False)
    expected = data.index[data["Protonated_SMILES"].ne("")]
    if (not np.array_equal(np.sort(ranked.Input_Index), expected)
            or not np.array_equal(np.sort(failed.Input_Index), data.index.difference(expected))):
        raise ValueError(f"{tag}: scored or failed rows differ from the reference. Check the failure TSV.")
    for table in (ranked, failed):
        if not np.array_equal(data.loc[table.Input_Index, "SMILES"], table.Smiles):
            raise ValueError(f"{tag}: SMILES and input row indices disagree.")
    labels = data.loc[ranked.Input_Index, "Label"].to_numpy()
    scores = ranked.SIREN_score.to_numpy(dtype=np.float32)
    order = np.lexsort((ranked.Input_Index.to_numpy(), -scores))
    if (not np.isfinite(scores).all() or not np.array_equal(order, np.arange(len(scores)))
            or not np.array_equal(ranked.Rank, np.arange(1, len(scores) + 1))):
        raise ValueError(f"{tag}: invalid scores or ranking.")
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    result = dict(dataset=tag, scored=len(labels), excluded=len(failed),
                  positives=int(labels.sum()), AUROC=roc_auc_score(labels, scores),
                  AUPRC=average_precision_score(labels, scores),
                  TPR_at_FPR_2pct=tpr[fpr <= 0.02].max())
    for pct in (2, 3, 5):
        n = math.ceil(len(labels) * pct / 100)
        result[f"EF{pct}"] = labels[:n].mean() / labels.mean()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["both", *DATASETS], default="both")
    parser.add_argument("--output", type=Path, default=Path("results/tar"))
    parser.add_argument("--num-cpu", type=int, default=12)
    parser.add_argument("--metrics-only", action="store_true",
                        help="Read existing ranking and failure TSVs without running inference.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tags = DATASETS if args.dataset == "both" else [args.dataset]
    results = []
    for tag in tags:
        source = ROOT / "dataset" / "benchmarks" / DATASETS[tag]
        output = args.output / f"{tag}.tsv"
        if not args.metrics_only:
            subprocess.run([
                sys.executable, str(ROOT / "predict.py"), "--rna", TAR,
                "--ligands", str(source), "--smiles-column", "SMILES",
                "--protonation-column", "Protonated_SMILES", "--device", "cuda",
                "--batch-size", "512", "--chunk-size", "4096", "--num-cpu", str(args.num_cpu),
                "--all", "--include-scores", "--output", str(output),
            ], check=True)
        results.append(summarize(tag, source, output))
    frame = pd.DataFrame(results)
    name = "metrics.csv" if args.dataset == "both" else f"{args.dataset}_metrics.csv"
    frame.to_csv(args.output / name, index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
