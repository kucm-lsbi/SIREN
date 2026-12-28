from __future__ import annotations

import gc
from functools import lru_cache
import math
import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

if not hasattr(np, "product"):
    np.product = np.prod
import pandas as pd
import torch
from dimorphite_dl import protonate_smiles
from mordred import ABCIndex, Calculator, DetourMatrix, MoRSE, descriptors
import networkx as nx
from multimolecule import RiNALMoModel, RnaTokenizer
from rdkit import Chem
from rdkit.Chem import AllChem, Lipinski
from transformers import AutoModel, AutoTokenizer

# Mordred 1.2 calls removed NumPy and NetworkX APIs. Keep the shims
# local to the affected descriptor modules, including spawned workers.
class _DescriptorNumpy:
    float = float

    def __getattr__(self, name):
        return getattr(np, name)


class _DescriptorNetworkX:
    @staticmethod
    def biconnected_component_subgraphs(graph, copy=True):
        for nodes in nx.biconnected_components(graph):
            component = graph.subgraph(nodes)
            yield component.copy() if copy else component

    def __getattr__(self, name):
        return getattr(nx, name)


if "float" not in vars(np):
    ABCIndex.np = MoRSE.np = _DescriptorNumpy()
if not hasattr(nx, "biconnected_component_subgraphs"):
    DetourMatrix.networkx = _DescriptorNetworkX()


RINALMO_MODEL = "multimolecule/rinalmo-giga"
CHEMBERTA_MODEL = "DeepChem/ChemBERTa-77M-MTR"
RINALMO_REVISION = "2a71f6f98fb41dd2e6542a5e131d3778111d1468"
CHEMBERTA_REVISION = "66b895cab8adebea0cb59a8effa66b2020f204ca"
MAX_RNA_LENGTH = 1024
CHEMBERTA_MAX_LENGTH = 512
CHEMBERTA_BATCH_SIZE = 64
RANDOM_SEED = 2026
RINALMO_DIM = 1280
CHEMBERTA_DIM = 384

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_MORDRED_PREPROCESSOR = MODULE_DIR / "assets" / "preprocessing" / "mordred_preprocessor.npz"

_MORDRED_WORKER_CALCULATOR = None
_MORDRED_WORKER_PREPROCESSOR = None


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def empty_device_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def value_to_float(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else np.nan
    except (TypeError, ValueError, OverflowError):
        return np.nan


def normalize_rna_sequence(sequence: str) -> str:
    if not isinstance(sequence, str):
        raise TypeError("RNA sequence must be a string.")
    sequence = "".join(sequence.upper().split()).replace("T", "U")
    if not sequence:
        raise ValueError("RNA sequence is empty.")
    invalid = sorted(set(sequence) - set("AUGCN"))
    if invalid:
        raise ValueError(f"Unsupported RNA characters: {invalid}")
    if len(sequence) > MAX_RNA_LENGTH:
        raise ValueError(f"RNA length {len(sequence)} exceeds the SIREN limit of {MAX_RNA_LENGTH}.")
    return sequence


def extract_residue_embedding(last_hidden_state, attention_mask, special_tokens_mask=None):
    valid = attention_mask[0].bool().clone()
    if special_tokens_mask is not None:
        valid &= ~special_tokens_mask[0].bool()
    else:
        positions = torch.where(valid)[0]
        if len(positions) >= 2:
            valid[positions[0]] = False
            valid[positions[-1]] = False
    return last_hidden_state[0][valid]


def standardize_largest_fragment(smiles: str) -> str:
    if pd.isna(smiles):
        raise ValueError("Missing SMILES.")
    smiles = str(smiles).strip()
    if not smiles:
        raise ValueError("Empty SMILES.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not fragments:
        raise ValueError(f"No molecular fragment found: {smiles}")
    organic = [
        fragment
        for fragment in fragments
        if any(atom.GetAtomicNum() == 6 for atom in fragment.GetAtoms())
    ]
    candidates = organic if organic else list(fragments)
    largest = max(candidates, key=lambda x: (x.GetNumHeavyAtoms(), x.GetNumAtoms()))
    return Chem.MolToSmiles(largest, canonical=True, isomericSmiles=True)


def protonate_at_ph74(smiles: str, requested: str | None = None) -> str:
    try:
        states = list(protonate_smiles(smiles, ph_min=7.4, ph_max=7.4, precision=0.1))
    except Exception as exc:
        warnings.warn(f"Protonation failed; checking input SMILES: {exc}", RuntimeWarning,
                      stacklevel=2)
        states = []
    if requested is not None:
        # Preserve an exact generated serialization before attempting a second
        # RDKit round trip, which can change stereo tags in bridged systems.
        candidates = set()
        for state in states or [smiles]:
            candidate = Chem.MolFromSmiles(state)
            if candidate is not None:
                candidates.add(Chem.MolToSmiles(candidate, isomericSmiles=True))
        if requested in candidates:
            return requested
        recorded = Chem.MolFromSmiles(requested)
        if recorded is None:
            raise ValueError("Invalid protonated SMILES.")
        target = Chem.MolToSmiles(recorded, isomericSmiles=True)
        if target in candidates:
            return target
        raise ValueError("Requested pH 7.4 SMILES is not a generated candidate.")
    try:
        # Dimorphite-DL returns a list built from a set. Define a stable
        # tie-break, without implying a population estimate at pH 7.4.
        selected = min(states) if states else smiles
        mol = Chem.MolFromSmiles(selected)
        if mol is None:
            raise ValueError("RDKit failed to parse protonated SMILES.")
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception as exc:
        warnings.warn(
            f"Protonation failed; using canonical SMILES: {exc}", RuntimeWarning, stacklevel=2
        )
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def generate_3d_molecule(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = RANDOM_SEED
    params.useRandomCoords = True
    params.enforceChirality = True
    params.numThreads = 1
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        status = AllChem.EmbedMolecule(
            mol, randomSeed=RANDOM_SEED, useRandomCoords=True, enforceChirality=True
        )
    if status != 0:
        raise RuntimeError("3D conformer generation failed.")
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    except Exception:
        pass
    return mol


def validate_mordred_preprocessor(preprocessor, calculator):
    required = {
        "n_features_in",
        "n_features_out",
        "keep_indices",
        "medians",
        "means",
        "stds",
        "standardized_clip",
        "feature_names_out",
    }
    missing = required - set(preprocessor)
    if missing:
        raise RuntimeError(f"Mordred preprocessor missing keys: {sorted(missing)}")
    raw_dim = len(calculator.descriptors)
    expected = int(preprocessor["n_features_in"])
    if raw_dim != expected:
        raise RuntimeError(
            f"Mordred descriptor mismatch: installed={raw_dim}, training={expected}. Use the same Mordred version used for SIREN training."
        )
    output_dim = int(preprocessor["n_features_out"])
    keep = np.asarray(preprocessor["keep_indices"], dtype=int)
    if (
        keep.ndim != 1
        or np.any(keep < 0)
        or np.any(keep >= raw_dim)
        or len(np.unique(keep)) != len(keep)
    ):
        raise RuntimeError(
            "Invalid Mordred preprocessor: keep_indices must be unique in-range indices."
        )
    if "feature_names_in" in preprocessor and list(preprocessor["feature_names_in"]) != [
        str(d) for d in calculator.descriptors
    ]:
        raise RuntimeError("Mordred descriptor order differs from training.")
    if list(preprocessor["feature_names_out"]) != [str(calculator.descriptors[i]) for i in keep]:
        raise RuntimeError("Mordred selected descriptor names differ from training.")
    if len(keep) != output_dim:
        raise RuntimeError("Invalid Mordred preprocessor: keep_indices length mismatch.")
    for key in ("medians", "means", "stds"):
        values = np.asarray(preprocessor[key], dtype=float)
        if values.shape != (output_dim,) or not np.isfinite(values).all():
            raise RuntimeError(
                f"Invalid Mordred preprocessor: {key} must be finite with length {output_dim}."
            )
    if np.any(np.asarray(preprocessor["stds"]) <= 0):
        raise RuntimeError("Invalid Mordred standard deviations.")
    clip = float(preprocessor["standardized_clip"])
    if not math.isfinite(clip) or clip <= 0:
        raise RuntimeError("Invalid Mordred clipping threshold.")


def apply_mordred_preprocessor(raw_vector, preprocessor):
    raw = np.asarray(raw_vector, dtype=np.float64).reshape(-1)
    expected = int(preprocessor["n_features_in"])
    if len(raw) != expected:
        raise ValueError(f"Mordred dimension mismatch: expected={expected}, observed={len(raw)}")
    raw = raw.copy()
    raw[~np.isfinite(raw)] = np.nan
    keep = np.asarray(preprocessor["keep_indices"], dtype=int)
    x = raw[keep].copy()
    medians = np.asarray(preprocessor["medians"], dtype=np.float64)
    invalid = ~np.isfinite(x)
    x[invalid] = medians[invalid]
    if not np.isfinite(x).all():
        raise RuntimeError("Non-finite Mordred values remain after imputation.")
    means = np.asarray(preprocessor["means"], dtype=np.float64)
    stds = np.asarray(preprocessor["stds"], dtype=np.float64)
    if np.any(stds <= 0):
        raise RuntimeError("Invalid saved Mordred standard deviations.")
    x = (x - means) / stds
    clip = float(preprocessor["standardized_clip"])
    x = np.clip(x, -clip, clip).astype(np.float32)
    if not np.isfinite(x).all():
        raise RuntimeError("Non-finite Mordred values after preprocessing.")
    return x


def _legacy_acceptor_count(molecule):
    # The legacy Lipinski SMARTS and current CalcNumHBA differ, e.g. for
    # N-substituted pyrroles. Keep the benchmark's descriptor definition.
    return len(molecule.GetSubstructMatches(Lipinski.HAcceptorSmarts, uniquify=True))


@lru_cache(maxsize=1)
def _descriptor_columns(calculator):
    return {str(d): i for i, d in enumerate(calculator.descriptors)}


def _distance_edge(molecule, name):
    """Recompute zero-valued MDE products in log space to avoid overflow."""
    mol = Chem.RemoveHs(molecule)
    element, pair = name[3:].split("-")
    atoms = [a for a in mol.GetAtoms() if a.GetSymbol() == element]
    left, right = map(int, pair)
    distances = Chem.GetDistanceMatrix(mol)
    values = [
        distances[a.GetIdx(), b.GetIdx()]
        for a in atoms if a.GetDegree() == left
        for b in atoms if b.GetDegree() == right
        if left != right or a.GetIdx() < b.GetIdx()
    ]
    if not values:
        return np.nan
    return len(values) / np.exp(np.log(values).mean())


def _lipinski_pass(hba, hbd, logp, mw):
    return hba <= 10 and hbd <= 5 and logp <= 5 and mw <= 500


def _compute_ligand_one(smiles, calculator, preprocessor):
    if isinstance(smiles, tuple):
        smiles, requested = smiles
    else:
        requested = None
    canonical = standardize_largest_fragment(smiles)
    protonated = protonate_at_ph74(canonical, requested)
    molecule = generate_3d_molecule(protonated)
    raw = np.asarray([value_to_float(v) for v in calculator(molecule)], dtype=np.float64)
    # Update the derived Lipinski flag together with its acceptor count.
    columns = _descriptor_columns(calculator)
    raw[columns["nHBAcc"]] = _legacy_acceptor_count(Chem.MolFromSmiles(protonated))
    inputs = [raw[columns[k]] for k in ("nHBAcc", "nHBDon", "SLogP", "MW")]
    if np.isfinite(inputs).all():
        raw[columns["Lipinski"]] = _lipinski_pass(*inputs)
    for key, index in columns.items():
        if key.startswith(("MDEC-", "MDEN-", "MDEO-")) and raw[index] == 0:
            raw[index] = _distance_edge(molecule, key)
    mordred = apply_mordred_preprocessor(raw, preprocessor)
    return canonical, protonated, mordred


def _init_mordred_worker(preprocessor):
    global _MORDRED_WORKER_CALCULATOR, _MORDRED_WORKER_PREPROCESSOR
    _MORDRED_WORKER_PREPROCESSOR = preprocessor
    _MORDRED_WORKER_CALCULATOR = Calculator(descriptors, ignore_3D=False)


def _ligand_worker(smiles):
    try:
        canonical, protonated, mordred = _compute_ligand_one(
            smiles, _MORDRED_WORKER_CALCULATOR, _MORDRED_WORKER_PREPROCESSOR
        )
        return {
            "ok": True,
            "canonical": canonical,
            "ph74": protonated,
            "mordred": mordred,
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "canonical": None,
            "ph74": None,
            "mordred": None,
            "error": f"{type(e).__name__}: {e}",
        }


def masked_mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def normalize_ligand_dataframe(
    df: pd.DataFrame,
    smiles_column: str = "Smiles",
    name_column: str | None = "Name",
    input_offset: int = 0,
    protonation_column: str | None = None,
) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate input column names after whitespace normalization.")
    if smiles_column not in df.columns:
        raise ValueError(f"Missing SMILES column '{smiles_column}'. Found: {df.columns.tolist()}")
    input_index = np.arange(input_offset, input_offset + len(df), dtype=np.int64)
    if name_column is None:
        names = pd.Series(input_index, index=df.index, dtype=object)
    elif name_column in df.columns:
        names = df[name_column].copy()
    elif name_column == "Name":
        names = pd.Series(input_index, index=df.index, dtype=object)
    else:
        raise ValueError(f"Missing name column '{name_column}'. Found: {df.columns.tolist()}")
    out = pd.DataFrame(
        {"Input_Index": input_index, "Name": names, "Smiles": df[smiles_column].copy()}
    )
    if protonation_column is not None:
        if protonation_column not in df.columns:
            raise ValueError(f"Missing protonation column '{protonation_column}'.")
        out["Protonated_SMILES"] = df[protonation_column].fillna("").astype(str).str.strip()
    missing_name = out["Name"].isna() | out["Name"].astype(str).str.strip().eq("")
    out.loc[missing_name, "Name"] = out.loc[missing_name, "Input_Index"].astype(str)
    out["Name"] = out["Name"].astype(str).str.strip()
    return out.reset_index(drop=True)


class SIRENPreprocessor:
    def __init__(
        self,
        device: str | torch.device = "auto",
        mordred_preprocessor_path: str | Path = DEFAULT_MORDRED_PREPROCESSOR,
        num_cpu: int = 1,
        chemberta_batch_size: int = CHEMBERTA_BATCH_SIZE,
    ):
        self.device = resolve_device(device)
        if num_cpu < 1 or chemberta_batch_size < 1:
            raise ValueError("num_cpu and chemberta_batch_size must be >= 1.")
        self.num_cpu = int(num_cpu)
        self.chemberta_batch_size = int(chemberta_batch_size)
        self.failed_records = []
        self.mordred_preprocessor_path = Path(mordred_preprocessor_path)
        if not self.mordred_preprocessor_path.is_file():
            raise FileNotFoundError(
                f"Required Mordred preprocessing artifact not found:\n{self.mordred_preprocessor_path}"
            )
        if self.mordred_preprocessor_path.suffix.lower() == ".npz":
            with np.load(self.mordred_preprocessor_path, allow_pickle=False) as data:
                self.mordred_preprocessor = {key: data[key] for key in data.files}
        else:
            import joblib  # Legacy support: only load artifacts from a trusted source.

            warnings.warn(
                "Loading a legacy pickle-based preprocessing file; use only trusted artifacts.",
                RuntimeWarning,
            )
            self.mordred_preprocessor = joblib.load(self.mordred_preprocessor_path)
        self.mordred_calculator = Calculator(descriptors, ignore_3D=False)
        validate_mordred_preprocessor(self.mordred_preprocessor, self.mordred_calculator)
        self.mordred_dim = int(self.mordred_preprocessor["n_features_out"])
        self.ligand_dim = CHEMBERTA_DIM + self.mordred_dim
        self._rna_tokenizer = None
        self._rna_model = None
        self._chem_tokenizer = None
        self._chem_model = None
        self._mordred_pool = None

    def _load_rna_encoder(self):
        if self._rna_model is not None:
            return
        self._rna_tokenizer = RnaTokenizer.from_pretrained(RINALMO_MODEL, revision=RINALMO_REVISION)
        self._rna_model = (
            RiNALMoModel.from_pretrained(RINALMO_MODEL, revision=RINALMO_REVISION)
            .to(self.device)
            .eval()
        )

    def _load_chem_encoder(self):
        if self._chem_model is not None:
            return
        self._chem_tokenizer = AutoTokenizer.from_pretrained(
            CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION, trust_remote_code=False
        )
        self._chem_model = (
            AutoModel.from_pretrained(
                CHEMBERTA_MODEL, revision=CHEMBERTA_REVISION, trust_remote_code=False
            )
            .to(self.device)
            .eval()
        )

    def _load_mordred_pool(self):
        if self.num_cpu <= 1 or self._mordred_pool is not None:
            return
        self._mordred_pool = ProcessPoolExecutor(
            max_workers=self.num_cpu,
            mp_context=mp.get_context("spawn"),
            initializer=_init_mordred_worker,
            initargs=(self.mordred_preprocessor,),
        )

    def release_rna_encoder(self):
        self._rna_model = None
        self._rna_tokenizer = None
        gc.collect()
        empty_device_cache()

    def release_chem_encoder(self):
        self._chem_model = None
        self._chem_tokenizer = None
        gc.collect()
        empty_device_cache()

    def release_mordred_pool(self):
        if self._mordred_pool is not None:
            self._mordred_pool.shutdown(wait=True)
            self._mordred_pool = None

    def release_all(self):
        self.release_rna_encoder()
        self.release_chem_encoder()
        self.release_mordred_pool()

    @torch.inference_mode()
    def encode_rna(self, sequence: str) -> torch.Tensor:
        sequence = normalize_rna_sequence(sequence)
        self._load_rna_encoder()
        encoded = self._rna_tokenizer(
            [sequence],
            padding=True,
            truncation=False,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        special_tokens_mask = encoded.pop("special_tokens_mask", None)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        if special_tokens_mask is not None:
            special_tokens_mask = special_tokens_mask.to(self.device)
        outputs = self._rna_model(**encoded)
        residue = (
            extract_residue_embedding(
                outputs.last_hidden_state, encoded["attention_mask"], special_tokens_mask
            )
            .detach()
            .float()
            .cpu()
            .contiguous()
        )
        if residue.shape != (len(sequence), RINALMO_DIM):
            raise RuntimeError(
                f"Unexpected RiNALMo shape: {tuple(residue.shape)}, expected=({len(sequence)},{RINALMO_DIM})"
            )
        if not torch.isfinite(residue).all():
            raise RuntimeError("RiNALMo produced non-finite values.")
        return residue

    @torch.inference_mode()
    def encode_chemberta(self, canonical_smiles: list[str]) -> torch.Tensor:
        if not canonical_smiles:
            return torch.empty((0, CHEMBERTA_DIM), dtype=torch.float32)
        self._load_chem_encoder()
        parts = []
        for start in range(0, len(canonical_smiles), self.chemberta_batch_size):
            batch = canonical_smiles[start : start + self.chemberta_batch_size]
            encoded = self._chem_tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=CHEMBERTA_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            outputs = self._chem_model(**encoded)
            embeddings = (
                masked_mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
                .detach()
                .float()
                .cpu()
                .contiguous()
            )
            if embeddings.ndim != 2 or embeddings.shape[1] != CHEMBERTA_DIM:
                raise RuntimeError(
                    f"Unexpected ChemBERTa shape: {tuple(embeddings.shape)}, expected [B,{CHEMBERTA_DIM}]"
                )
            if not torch.isfinite(embeddings).all():
                raise RuntimeError("ChemBERTa produced non-finite values.")
            parts.append(embeddings)
        return torch.cat(parts, dim=0)

    def _record_failure(self, row, error):
        self.failed_records.append(
            {
                "Input_Index": int(row["Input_Index"]),
                "Name": str(row["Name"]),
                "Smiles": "" if pd.isna(row["Smiles"]) else str(row["Smiles"]),
                "Error": str(error),
            }
        )

    def _compute_chunk_cpu(self, chunk_df: pd.DataFrame):
        smiles = chunk_df["Smiles"].tolist()
        if "Protonated_SMILES" in chunk_df:
            smiles = [(s, state or None) for s, state in zip(smiles, chunk_df["Protonated_SMILES"])]
        if self.num_cpu <= 1:
            results = []
            for value in smiles:
                try:
                    canonical, protonated, mordred = _compute_ligand_one(
                        value, self.mordred_calculator, self.mordred_preprocessor
                    )
                    results.append(
                        {
                            "ok": True,
                            "canonical": canonical,
                            "ph74": protonated,
                            "mordred": mordred,
                            "error": None,
                        }
                    )
                except Exception as e:
                    results.append(
                        {
                            "ok": False,
                            "canonical": None,
                            "ph74": None,
                            "mordred": None,
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
        else:
            self._load_mordred_pool()
            chunksize = max(1, len(smiles) // (self.num_cpu * 8))
            results = list(self._mordred_pool.map(_ligand_worker, smiles, chunksize=chunksize))
        success, canonical, ph74, mordred = [], [], [], []
        for i, result in enumerate(results):
            if result["ok"]:
                success.append(i)
                canonical.append(result["canonical"])
                ph74.append(result["ph74"])
                mordred.append(torch.from_numpy(result["mordred"]))
            else:
                self._record_failure(chunk_df.iloc[i], result["error"])
        if not success:
            return (
                chunk_df.iloc[0:0].copy(),
                torch.empty((0, self.mordred_dim), dtype=torch.float32),
                [],
            )
        metadata = chunk_df.iloc[success].copy().reset_index(drop=True)
        metadata["Canonical_Smiles"] = canonical
        metadata["Protonated_SMILES"] = ph74
        mordred_tensor = torch.stack(mordred, dim=0).float().contiguous()
        if mordred_tensor.shape != (len(metadata), self.mordred_dim):
            raise RuntimeError(
                f"Unexpected Mordred shape: {tuple(mordred_tensor.shape)}, expected=({len(metadata)},{self.mordred_dim})"
            )
        return metadata, mordred_tensor, canonical

    def encode_ligand_chunk(self, chunk_df: pd.DataFrame):
        metadata, mordred, canonical = self._compute_chunk_cpu(chunk_df)
        if len(metadata) == 0:
            return metadata, torch.empty((0, self.ligand_dim), dtype=torch.float32)
        chemberta = self.encode_chemberta(canonical)
        if len(chemberta) != len(mordred):
            raise RuntimeError(
                f"ChemBERTa/Mordred row mismatch: ChemBERTa={len(chemberta)}, Mordred={len(mordred)}"
            )
        combined = torch.cat([chemberta, mordred], dim=-1).float().contiguous()
        if combined.shape != (len(metadata), self.ligand_dim):
            raise RuntimeError(
                f"Unexpected ligand embedding shape: {tuple(combined.shape)}, expected=({len(metadata)},{self.ligand_dim})"
            )
        if not torch.isfinite(combined).all():
            raise RuntimeError("Combined ligand representation contains non-finite values.")
        return metadata, combined

    @staticmethod
    def _resolve_file_columns(
        path: str | Path, smiles_column: str, name_column: str | None,
        protonation_column: str | None = None,
    ):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Ligand input not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".csv":
            sep = ","
        elif suffix == ".tsv":
            sep = "\t"
        else:
            raise ValueError("Ligand input must be a .csv or .tsv file.")
        # Inspect the raw header before pandas can silently mangle duplicate names.
        import csv

        with path.open(encoding="utf-8-sig", newline="") as handle:
            raw_columns = next(csv.reader(handle, delimiter=sep), [])
        columns = [str(c).strip() for c in raw_columns]
        if not columns:
            raise ValueError("Ligand input has no header.")
        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate input column names after whitespace normalization.")
        if protonation_column is not None and protonation_column not in columns:
            raise ValueError(f"Missing protonation column '{protonation_column}'.")
        if smiles_column not in columns:
            raise ValueError(f"Missing SMILES column '{smiles_column}'. Found: {columns}")
        if name_column is None:
            resolved_name = None
        elif name_column in columns:
            resolved_name = name_column
        elif name_column == "Name":
            resolved_name = None
        else:
            raise ValueError(f"Missing name column '{name_column}'. Found: {columns}")
        return path, sep, resolved_name

    @staticmethod
    def _read_table(path, sep, chunksize):
        # Read all columns so padded headers can be normalized consistently.
        # Strings preserve compound IDs such as 001 and NA.
        return pd.read_csv(
            path,
            sep=sep,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
            chunksize=chunksize,
        )

    @staticmethod
    def count_ligands(ligand_input, smiles_column: str = "Smiles") -> int:
        if isinstance(ligand_input, pd.DataFrame):
            normalize_ligand_dataframe(ligand_input, smiles_column, None)
            return len(ligand_input)
        path, sep, _ = SIRENPreprocessor._resolve_file_columns(ligand_input, smiles_column, None)
        return sum(len(chunk) for chunk in SIRENPreprocessor._read_table(path, sep, 250_000))

    def iter_ligand_feature_chunks(
        self,
        ligand_input: str | Path | pd.DataFrame,
        chunk_size: int = 4096,
        smiles_column: str = "Smiles",
        name_column: str | None = "Name",
        protonation_column: str | None = None,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0.")
        self.failed_records = []
        if isinstance(ligand_input, pd.DataFrame):
            normalized = normalize_ligand_dataframe(
                ligand_input, smiles_column=smiles_column, name_column=name_column, input_offset=0,
                protonation_column=protonation_column,
            )
            for start in range(0, len(normalized), chunk_size):
                chunk = normalized.iloc[start : start + chunk_size].copy()
                metadata, embeddings = self.encode_ligand_chunk(chunk)
                yield metadata, embeddings, len(chunk)
            return
        path, sep, resolved_name = self._resolve_file_columns(
            ligand_input, smiles_column, name_column, protonation_column
        )
        offset = 0
        for raw in self._read_table(path, sep, chunk_size):
            chunk = normalize_ligand_dataframe(
                raw, smiles_column=smiles_column, name_column=resolved_name, input_offset=offset,
                protonation_column=protonation_column,
            )
            offset += len(raw)
            metadata, embeddings = self.encode_ligand_chunk(chunk)
            yield metadata, embeddings, len(chunk)
