from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ._paths import output_paths
from .model import RNALigandInteractionModel
from .preprocessing import (
    DEFAULT_MORDRED_PREPROCESSOR,
    RINALMO_DIM,
    SIRENPreprocessor,
    normalize_ligand_dataframe,
    normalize_rna_sequence,
)
from .preprocessing import resolve_device as resolve_prediction_device

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = MODULE_DIR / "assets" / "weight" / "SIREN.pt"


def load_siren_model(checkpoint_path: str | Path, device: torch.device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SIREN checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required = {"model_state_dict", "config", "rna_dim", "ligand_dim"}
    missing = required - set(checkpoint)
    if missing:
        raise RuntimeError(f"Invalid SIREN checkpoint. Missing keys: {sorted(missing)}")
    config = checkpoint["config"]
    if not isinstance(config, dict):
        raise TypeError("checkpoint['config'] must be a dict.")
    rna_dim = int(checkpoint["rna_dim"])
    ligand_dim = int(checkpoint["ligand_dim"])
    model = RNALigandInteractionModel(
        rna_input_dim=rna_dim,
        ligand_input_dim=ligand_dim,
        hidden_dim=int(config.get("hidden_dim", 256)),
        head_hidden_dim=int(config.get("head_hidden_dim", 512)),
        dropout=float(config.get("dropout", 0.15)),
        detach_propensity_encoder=bool(config.get("detach_propensity_encoder", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint, rna_dim, ligand_dim


class SIRENPredictor:
    def __init__(
        self,
        device: str | torch.device = "auto",
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        num_cpu: int = 1,
        chemberta_batch_size: int = 64,
        mordred_preprocessor_path: str | Path = DEFAULT_MORDRED_PREPROCESSOR,
    ):
        self.device = resolve_prediction_device(device)
        self.model, self.checkpoint, self.rna_dim, self.ligand_dim = load_siren_model(
            checkpoint_path, self.device
        )
        self.config = self.checkpoint["config"]
        self.preprocessor = SIRENPreprocessor(
            device=self.device,
            num_cpu=num_cpu,
            chemberta_batch_size=chemberta_batch_size,
            mordred_preprocessor_path=mordred_preprocessor_path,
        )
        if self.rna_dim != RINALMO_DIM:
            raise RuntimeError(
                f"Checkpoint/RiNALMo dimension mismatch: checkpoint={self.rna_dim}, preprocessing={RINALMO_DIM}"
            )
        if self.ligand_dim != self.preprocessor.ligand_dim:
            raise RuntimeError(
                f"Checkpoint/ligand dimension mismatch: checkpoint={self.ligand_dim}, preprocessing={self.preprocessor.ligand_dim}"
            )
        rna_config = str(self.config.get("rna_config", ""))
        ligand_config = str(self.config.get("ligand_config", ""))
        if rna_config and rna_config != "RiNALMo":
            raise RuntimeError(f"Unexpected RNA config: {rna_config}")
        if ligand_config and ligand_config != "ChemBERTa+Mordred":
            raise RuntimeError(f"Unexpected ligand config: {ligand_config}")

    def close(self):
        self.preprocessor.release_all()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    @torch.inference_mode()
    def encode_target_once(self, rna_embedding: torch.Tensor) -> torch.Tensor:
        if rna_embedding.ndim != 2 or rna_embedding.shape[-1] != self.rna_dim:
            raise ValueError(
                f"RNA embedding must be [L,{self.rna_dim}], observed={tuple(rna_embedding.shape)}"
            )
        x = rna_embedding.unsqueeze(0).to(self.device, non_blocking=True)
        mask = torch.ones((1, x.shape[1]), dtype=torch.bool, device=self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            return self.model.rna_encoder(x, mask)

    @torch.inference_mode()
    def score_embeddings(
        self,
        pooled_rna: torch.Tensor,
        ligand_embeddings: torch.Tensor,
        batch_size: int,
        *,
        return_logits: bool = False,
        encoded: bool = True,
    ) -> np.ndarray:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0.")
        if ligand_embeddings.ndim != 2 or ligand_embeddings.shape[-1] != self.ligand_dim:
            raise ValueError(
                f"Ligand embeddings must be [N,{self.ligand_dim}], observed={tuple(ligand_embeddings.shape)}"
            )
        cuda = self.device.type == "cuda"
        parts = []
        for start in range(0, len(ligand_embeddings), batch_size):
            ligand = (
                ligand_embeddings[start : start + batch_size]
                .to(self.device, non_blocking=True)
                .unsqueeze(1)
            )
            ligand_mask = torch.ones((ligand.shape[0], 1), dtype=torch.bool, device=self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                if encoded:
                    features = self.model.ligand_encoder(ligand, ligand_mask)
                    outputs = self.model.forward_from_encoded(
                        pooled_rna.expand(len(ligand), -1), features
                    )
                else:
                    # Match the paper's batch shapes, including the RNA attention pool.
                    rna = pooled_rna.expand(len(ligand), -1, -1).contiguous()
                    mask = torch.ones(rna.shape[:2], dtype=torch.bool, device=self.device)
                    outputs = self.model(rna, mask, ligand, ligand_mask)
            logits = outputs["pair_logit"]
            if cuda and logits.dtype != torch.float16:
                raise RuntimeError("CUDA AMP must produce FP16 pair logits.")
            if not torch.isfinite(logits).all():
                raise RuntimeError("Model produced NaN/inf logits.")
            # Apply sigmoid on the GPU before widening for export.
            values = logits if return_logits else torch.sigmoid(logits if cuda else logits.float())
            parts.append(values.float().cpu())
        if not parts:
            return np.empty((0,), dtype=np.float32)
        return torch.cat(parts).reshape(-1).numpy()

    def predict(
        self,
        rna_sequence: str,
        ligand_file: str | Path | pd.DataFrame,
        batch_size: int = 512,
        chunk_size: int = 4096,
        output_path: str | Path | None = None,
        smiles_column: str = "Smiles",
        name_column: str | None = "Name",
        show_progress: bool = True,
        overwrite: bool = False,
        top_k: int | None = 100,
        include_scores: bool = False,
        protonation_column: str | None = None,
    ) -> pd.DataFrame:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0.")
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer or None for all results.")
        columns = ["Rank", "Name", "Smiles"]
        if include_scores:
            columns.append("SIREN_score")
        columns.append("Input_Index")
        rna_sequence = normalize_rna_sequence(rna_sequence)
        self.preprocessor.failed_records = []
        if output_path is not None:
            output_paths(
                output_path,
                None if isinstance(ligand_file, pd.DataFrame) else ligand_file,
                overwrite,
            )
        if isinstance(ligand_file, pd.DataFrame):
            normalize_ligand_dataframe(
                ligand_file, smiles_column, name_column, protonation_column=protonation_column
            )
        else:
            self.preprocessor._resolve_file_columns(
                ligand_file, smiles_column, name_column, protonation_column
            )
        total = self.preprocessor.count_ligands(ligand_file, smiles_column=smiles_column)
        if total == 0:
            raise ValueError("Ligand input contains no rows.")
        print("Device:", self.device)
        print("RNA config:", self.config.get("rna_config", "unknown"))
        print("Ligand config:", self.config.get("ligand_config", "unknown"))
        print("RNA preprocessing...")

        try:
            rna_embedding = self.preprocessor.encode_rna(rna_sequence)
            print("RNA embedding:", tuple(rna_embedding.shape))
            cuda = self.device.type == "cuda"
            target = (rna_embedding.unsqueeze(0).to(self.device) if cuda
                      else self.encode_target_once(rna_embedding))
            print("Scoring:", "CUDA AMP + FP16 sigmoid" if cuda else "FP32 sigmoid")
        finally:
            self.preprocessor.release_rna_encoder()

        result_frames = []
        scored_count = 0
        progress = tqdm(
            total=total,
            desc="SIREN screening",
            unit="ligand",
            dynamic_ncols=True,
            disable=not show_progress,
        )
        try:
            for (
                metadata,
                ligand_embeddings,
                input_count,
            ) in self.preprocessor.iter_ligand_feature_chunks(
                ligand_file,
                chunk_size=chunk_size,
                smiles_column=smiles_column,
                name_column=name_column,
                protonation_column=protonation_column,
            ):
                if len(metadata):
                    scores = self.score_embeddings(
                        target, ligand_embeddings, batch_size=batch_size, encoded=not cuda
                    )
                    if len(scores) != len(metadata):
                        raise RuntimeError(
                            f"Prediction count mismatch: expected={len(metadata)}, observed={len(scores)}"
                        )
                    result_frames.append(
                        pd.DataFrame(
                            {
                                "Input_Index": metadata["Input_Index"].to_numpy(),
                                "Name": metadata["Name"].to_numpy(),
                                "Smiles": metadata["Smiles"].to_numpy(),
                                "SIREN_score": scores,
                            }
                        )
                    )
                    scored_count += len(metadata)
                    if top_k is not None:
                        # Keep at most K candidates between chunks, rather than the full library.
                        result_frames = [rank_candidates(pd.concat(result_frames), top_k)]
                progress.update(input_count)
        finally:
            progress.close()
            self.preprocessor.release_chem_encoder()
            self.preprocessor.release_mordred_pool()

        failed = pd.DataFrame(
            self.preprocessor.failed_records, columns=["Input_Index", "Name", "Smiles", "Error"]
        )
        if not result_frames:
            if output_path is not None:
                save_predictions(pd.DataFrame(columns=columns), output_path)
                save_failed(failed, output_path)
            raise RuntimeError("No ligand predictions were produced; inspect the failure table.")

        results = rank_candidates(pd.concat(result_frames, ignore_index=True), top_k)
        results = results.reset_index(drop=True)
        results.insert(0, "Rank", np.arange(1, len(results) + 1, dtype=np.int64))
        results = results[columns]

        if output_path is not None:
            save_predictions(results, output_path)
            save_failed(failed, output_path)
        print(f"Scored ligands: {scored_count:,}")
        print(f"Selected ligands: {len(results):,}")
        print(f"Failed ligands: {len(failed):,}")
        return results


def rank_candidates(candidates: pd.DataFrame, top_k: int | None) -> pd.DataFrame:
    ranked = candidates.sort_values(
        ["SIREN_score", "Input_Index"], ascending=[False, True], kind="stable"
    )
    return ranked if top_k is None else ranked.head(top_k)


def save_predictions(dataframe: pd.DataFrame, output_path: str | Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".csv":
        dataframe.to_csv(output_path, index=False)
    elif suffix == ".tsv":
        dataframe.to_csv(output_path, sep="\t", index=False)
    else:
        raise ValueError("Output must be .csv or .tsv.")
    print("Predictions saved:", output_path.resolve())


def save_failed(dataframe: pd.DataFrame, output_path: str | Path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() not in {".csv", ".tsv"}:
        raise ValueError("Output must be .csv or .tsv.")
    failed_path = output_path.with_name(output_path.stem + "_failed" + output_path.suffix)
    if failed_path.suffix.lower() == ".csv":
        dataframe.to_csv(failed_path, index=False)
    else:
        dataframe.to_csv(failed_path, sep="\t", index=False)
    print("Failed ligands saved:", failed_path.resolve())
