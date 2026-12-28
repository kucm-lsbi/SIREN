import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from SIREN._paths import output_paths
from SIREN.model import MaskedAttentionPool
from SIREN.prediction import DEFAULT_CHECKPOINT, SIRENPredictor, load_siren_model, rank_candidates
from SIREN.preprocessing import (
    SIRENPreprocessor,
    apply_mordred_preprocessor,
    protonate_at_ph74,
    generate_3d_molecule,
    normalize_ligand_dataframe,
    normalize_rna_sequence,
    validate_mordred_preprocessor,
)


class Inputs(unittest.TestCase):
    def test_protonation_is_independent_of_candidate_order(self):
        choices = ["CCN", "CC[NH3+]"]
        with patch("SIREN.preprocessing.protonate_smiles",
                   side_effect=[choices, choices[::-1], []]):
            self.assertEqual(protonate_at_ph74("CCN"), protonate_at_ph74("CCN"))
            self.assertEqual(protonate_at_ph74("CCN"), "CCN")

    def test_mordred_compatibility_before_imputation(self):
        from mordred import Calculator, descriptors
        molecule = generate_3d_molecule("CCOc1ccccc1")
        raw = Calculator(descriptors, ignore_3D=False)(molecule)
        for name in ("ABC", "ABCGG", "Mor28v", "SpMax_Dt", "DetourIndex"):
            with self.subTest(name=name):
                self.assertTrue(np.isfinite(float(raw[name])))

    def test_legacy_hbond_acceptor_definition(self):
        from rdkit import Chem
        from SIREN.preprocessing import _legacy_acceptor_count
        self.assertEqual(_legacy_acceptor_count(Chem.MolFromSmiles("Cn1cccc1")), 1)
        self.assertEqual(_legacy_acceptor_count(Chem.MolFromSmiles("CC(=O)N")), 1)

    def test_explicit_protonation_candidate_is_required(self):
        with patch("SIREN.preprocessing.protonate_smiles", return_value=["CCN", "CC[NH3+]"]):
            self.assertEqual(protonate_at_ph74("CCN", "CC[NH3+]"), "CC[NH3+]")
            with self.assertRaisesRegex(ValueError, "not a generated candidate"):
                protonate_at_ph74("CCN", "CCO")

    def test_exact_generated_serialization_is_preserved(self):
        from rdkit import Chem
        state = "C[C@]12C[NH+]3C[C@](C)(C[NH+](C1)[C@H]3c1ccco1)[C@@H]2O"
        recorded = Chem.MolToSmiles(Chem.MolFromSmiles(state))
        with patch("SIREN.preprocessing.protonate_smiles", return_value=[state]):
            self.assertEqual(protonate_at_ph74(state, recorded), recorded)

    def test_protonation_matches_structure_and_stereochemistry(self):
        with patch("SIREN.preprocessing.protonate_smiles", return_value=["F/C=C/Cl"]):
            self.assertEqual(protonate_at_ph74("F/C=C/Cl", "Cl/C=C/F"), "F/C=C/Cl")
            with self.assertRaisesRegex(ValueError, "not a generated candidate"):
                protonate_at_ph74("F/C=C/Cl", "F/C=C\\Cl")

    def test_protonation_empty_list_accepts_only_input(self):
        with patch("SIREN.preprocessing.protonate_smiles", return_value=[]):
            self.assertEqual(protonate_at_ph74("CCN", "NCC"), "CCN")
            with self.assertRaises(ValueError):
                protonate_at_ph74("CCN", "CC[NH3+]")

    def test_protonation_column_is_opt_in(self):
        frame = pd.DataFrame({"Smiles": ["CCN", "CCO"], "state": ["CC[NH3+]", None]})
        self.assertNotIn("Protonated_SMILES", normalize_ligand_dataframe(frame))
        normalized = normalize_ligand_dataframe(frame, protonation_column="state")
        self.assertEqual(normalized.Protonated_SMILES.tolist(), ["CC[NH3+]", ""])
        with self.assertRaisesRegex(ValueError, "Missing protonation"):
            normalize_ligand_dataframe(frame, protonation_column="unknown")

    def test_distance_edge_and_lipinski(self):
        from rdkit import Chem
        from SIREN.preprocessing import _distance_edge, _lipinski_pass
        self.assertAlmostEqual(_distance_edge(Chem.MolFromSmiles("CCCC"), "MDEC-12"),
                               4 / np.sqrt(2))
        self.assertTrue(_lipinski_pass(10, 5, 5, 500))
        self.assertFalse(_lipinski_pass(11, 5, 5, 500))

    def test_rna_normalization(self):
        self.assertEqual(normalize_rna_sequence(" atg\ncn "), "AUGCN")
        for bad in ["", "AXG", "A" * 1025]:
            with self.assertRaises(ValueError):
                normalize_rna_sequence(bad)
        with self.assertRaises(TypeError):
            normalize_rna_sequence(None)

    def test_name_fallback_and_duplicate_header(self):
        frame = normalize_ligand_dataframe(
            pd.DataFrame({"Smiles": ["CCO", "CC"], "Name": ["", None]}), input_offset=7
        )
        self.assertEqual(frame.Name.tolist(), ["7", "8"])
        with self.assertRaises(ValueError):
            normalize_ligand_dataframe(pd.DataFrame([["x", "y"]], columns=["Smiles", " Smiles "]))

    def test_csv_tsv_strings_and_whitespace(self):
        pp = SIRENPreprocessor()
        with tempfile.TemporaryDirectory() as d:
            for suffix, sep in [(".csv", ","), (".tsv", "\t")]:
                path = Path(d) / ("ligands" + suffix)
                path.write_text(
                    f" Name {sep} Smiles \n001{sep}CCO\nNA{sep}CC\n", encoding="utf-8-sig"
                )
                self.assertEqual(pp.count_ligands(path), 2)
                with patch.object(
                    pp,
                    "encode_ligand_chunk",
                    side_effect=lambda df: (df, torch.zeros(len(df), pp.ligand_dim)),
                ):
                    chunks = list(pp.iter_ligand_feature_chunks(path, chunk_size=1))
                self.assertEqual([x[0].Name.iloc[0] for x in chunks], ["001", "NA"])
                self.assertEqual([x[0].Input_Index.iloc[0] for x in chunks], [0, 1])

    def test_custom_columns(self):
        frame = normalize_ligand_dataframe(
            pd.DataFrame({" ID ": ["001"], " SMILES ": ["CCO"]}), "SMILES", "ID"
        )
        self.assertEqual(frame.Name.tolist(), ["001"])
        with self.assertRaises(ValueError):
            normalize_ligand_dataframe(frame, name_column="absent")

    def test_bad_file_headers(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.csv"
            for content in [
                "",
                "Name,Wrong\nx,CCO\n",
                "Smiles,Smiles\nCCO,CC\n",
                "Smiles, Smiles \nCCO,CC\n",
            ]:
                path.write_text(content)
                with self.assertRaises(ValueError):
                    SIRENPreprocessor.count_ligands(path)

    def test_output_protection(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "x.csv"
            output.write_text("keep")
            with self.assertRaises(FileExistsError):
                output_paths(output)
            self.assertEqual(output_paths(output, overwrite=True)[0], output)
            with self.assertRaises(ValueError):
                output_paths(output, output, True)
            with self.assertRaises(ValueError):
                output_paths(output, Path(d) / "x_failed.csv", True)
            with self.assertRaises(ValueError):
                output_paths(Path(d) / "x.txt")

    def test_cli_help_without_torch_import(self):
        # Run the help entry point in a subprocess and inspect loaded modules.
        code = "import sys; from SIREN.cli import main; sys.argv=['siren','--help'];\ntry: main()\nexcept SystemExit as e: assert e.code == 0\nassert 'torch' not in sys.modules"
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_cli_selection_options(self):
        from SIREN.cli import main

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ligands.csv"
            path.write_text("Smiles\nCCO\n")
            base = ["--rna", "ACGU", "--ligands", str(path), "--output", str(Path(d) / "out.csv")]
            for options, k, scores in [
                ([], 100, False),
                (["--top-k", "7"], 7, False),
                (["--all", "--include-scores"], None, True),
            ]:
                with (
                    patch("SIREN.prediction.SIRENPredictor") as cls,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    cls.return_value.__enter__.return_value.predict.return_value = pd.DataFrame()
                    main(base + options)
                    kwargs = cls.return_value.__enter__.return_value.predict.call_args.kwargs
                    self.assertEqual(kwargs["top_k"], k)
                    self.assertEqual(kwargs["include_scores"], scores)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                main(base + ["--all", "--top-k", "7"])
            self.assertEqual(exc.exception.code, 2)


class AssetsAndScoring(unittest.TestCase):
    def test_safe_checkpoint_and_dimensions(self):
        model, checkpoint, rna_dim, ligand_dim = load_siren_model(
            DEFAULT_CHECKPOINT, torch.device("cpu")
        )
        self.assertFalse(model.training)
        self.assertEqual((rna_dim, ligand_dim), (1280, 2050))
        self.assertIn("model_state_dict", checkpoint)

    def test_preprocessor_integrity_and_imputation(self):
        pp = SIRENPreprocessor()
        p = pp.mordred_preprocessor
        raw = np.full(int(p["n_features_in"]), np.nan)
        observed = apply_mordred_preprocessor(raw, p)
        expected = np.clip((p["medians"] - p["means"]) / p["stds"], -10, 10).astype(np.float32)
        np.testing.assert_array_equal(observed, expected)
        self.assertEqual(observed.shape, (1666,))
        for key, value in [
            ("stds", np.zeros(1666)),
            ("means", np.full(1666, np.nan)),
            ("keep_indices", np.zeros(1666, dtype=int)),
            ("feature_names_out", np.full(1666, "wrong")),
        ]:
            with self.assertRaises(RuntimeError):
                validate_mordred_preprocessor(dict(p, **{key: value}), pp.mordred_calculator)

    def test_attention_ignores_padding(self):
        torch.manual_seed(7)
        pool = MaskedAttentionPool(4, 8, 0).eval()
        x = torch.randn(1, 2, 4)
        padded = torch.cat([x, torch.full((1, 3, 4), 1000.0)], dim=1)
        torch.testing.assert_close(
            pool(x, torch.ones(1, 2, dtype=torch.bool)),
            pool(padded, torch.tensor([[True, True, False, False, False]])),
        )

    def test_cpu_fp32_sigmoid_fallback(self):
        class Head:
            def ligand_encoder(self, value, mask):
                return value[:, 0]

            def forward_from_encoded(self, rna, ligand):
                return {"pair_logit": ligand[:, 0].half()}

        p = object.__new__(SIRENPredictor)
        p.device, p.ligand_dim, p.model = torch.device("cpu"), 1, Head()
        logits = torch.tensor([[-26.3125], [-22.28125]])
        scores = p.score_embeddings(torch.zeros(1, 1), logits, 1)
        self.assertTrue((scores > 0).all())
        self.assertGreater(scores[1], scores[0])
        np.testing.assert_allclose(scores, torch.sigmoid(logits[:, 0].float()).numpy())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_scores_match_fp16_sigmoid(self):
        p = object.__new__(SIRENPredictor)
        p.device = torch.device("cuda")
        p.model, _, p.rna_dim, p.ligand_dim = load_siren_model(DEFAULT_CHECKPOINT, p.device)
        rna = torch.randn(1, 5, p.rna_dim, device=p.device)
        lig = torch.randn(3, p.ligand_dim)
        with torch.no_grad():
            p.model.pair_head.weight.zero_()
            for bias in (-24., -1.1):
                p.model.pair_head.bias.fill_(bias)
                scores = p.score_embeddings(rna, lig, 2, encoded=False)
                expected = torch.tensor([bias]*3, device="cuda", dtype=torch.float16).sigmoid()
                np.testing.assert_array_equal(scores, expected.float().cpu().numpy())

    def test_scoring_batch_invariance(self):
        model, _, rna_dim, ligand_dim = load_siren_model(DEFAULT_CHECKPOINT, torch.device("cpu"))
        p = object.__new__(SIRENPredictor)
        p.device, p.rna_dim, p.ligand_dim, p.model = (
            torch.device("cpu"),
            rna_dim,
            ligand_dim,
            model,
        )
        torch.manual_seed(9)
        rna = p.encode_target_once(torch.randn(3, rna_dim))
        ligands = torch.randn(4, ligand_dim)
        np.testing.assert_allclose(
            p.score_embeddings(rna, ligands, 1),
            p.score_embeddings(rna, ligands, 4),
            rtol=1e-4,
            atol=1e-7,
        )


class PredictionLifecycle(unittest.TestCase):
    def setUp(self):
        self.pp = SIRENPreprocessor()
        self.predictor = object.__new__(SIRENPredictor)
        p = self.predictor
        p.preprocessor, p.device, p.config = self.pp, torch.device("cpu"), {}
        p.encode_target_once = lambda embedding: torch.zeros(1, 2)
        p.score_embeddings = lambda pooled, embeddings, batch_size, **kwargs: np.full(
            len(embeddings), 0.25, dtype=np.float32
        )
        self.pp.encode_rna = lambda seq: torch.zeros(len(seq), 1280)

        def encode(df):
            valid = df[df.Smiles != "bad"].copy()
            for _, row in df[df.Smiles == "bad"].iterrows():
                self.pp._record_failure(row, "invalid")
            features = torch.zeros(len(valid), 2050)
            features[:, 0] = torch.tensor(valid.Input_Index.to_numpy(), dtype=torch.float32)
            return valid, features

        self.pp.encode_ligand_chunk = encode

    def run_predict(self, frame, path, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.predictor.predict(
                "ACGU", frame, output_path=path, show_progress=False, **kwargs
            )

    def test_repeat_clears_failures_and_preserves_join_index(self):
        frame = pd.DataFrame({"Name": ["same", "same", "same"], "Smiles": ["CCO", "bad", "CC"]})
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "sub/x.tsv"
            result = self.run_predict(frame, out, chunk_size=1)
            self.assertEqual(result.Input_Index.tolist(), [0, 2])
            self.assertEqual(len(pd.read_csv(out.with_name("x_failed.tsv"), sep="\t")), 1)
            self.run_predict(frame.iloc[[0]], out, overwrite=True)
            self.assertEqual(len(pd.read_csv(out.with_name("x_failed.tsv"), sep="\t")), 0)
            self.assertEqual(self.pp.failed_records, [])

    def test_all_failed_replaces_previous_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.csv"
            self.run_predict(pd.DataFrame({"Smiles": ["CCO"]}), out)
            with self.assertRaises(RuntimeError):
                self.run_predict(pd.DataFrame({"Smiles": ["bad"]}), out, overwrite=True)
            self.assertEqual(len(pd.read_csv(out)), 0)
            self.assertEqual(len(pd.read_csv(out.with_name("x_failed.csv"))), 1)

    def test_empty_input_rejected_before_rna(self):
        with patch.object(self.pp, "encode_rna") as encode:
            with self.assertRaises(ValueError):
                self.run_predict(pd.DataFrame({"Smiles": []}), None)
            encode.assert_not_called()

    def test_rna_encoder_released_after_error(self):
        with (
            patch.object(self.pp, "encode_rna", side_effect=RuntimeError("test")),
            patch.object(self.pp, "release_rna_encoder") as release,
        ):
            with self.assertRaises(RuntimeError):
                self.run_predict(pd.DataFrame({"Smiles": ["CCO"]}), None)
            release.assert_called_once()

    def test_context_releases_resources(self):
        with patch.object(self.pp, "release_all") as release:
            with self.predictor:
                pass
            release.assert_called_once()


class RankingSelection(unittest.TestCase):
    setUp = PredictionLifecycle.setUp
    run_predict = PredictionLifecycle.run_predict

    def set_logits(self, values):
        values = torch.sigmoid(torch.tensor(values, dtype=torch.float32)).numpy()
        self.predictor.score_embeddings = lambda pooled, embeddings, batch_size, **kwargs: values[
            embeddings[:, 0].long().numpy()
        ]

    def test_default_selects_100_without_scores(self):
        self.set_logits(np.linspace(-4, 4, 137))
        result = self.run_predict(pd.DataFrame({"Smiles": ["CCO"] * 137}), None, chunk_size=11)
        self.assertEqual(result.Input_Index.tolist(), list(range(136, 36, -1)))
        self.assertEqual(result.columns.tolist(), ["Rank", "Name", "Smiles", "Input_Index"])
        self.assertEqual(result.Rank.tolist(), list(range(1, 101)))

    def test_top_k_matches_full_ranking_across_chunks(self):
        self.set_logits([2, 8, 8, -120, 7, 120, 100, 0, 8])
        frame = pd.DataFrame({"Name": ["same"] * 9, "Smiles": ["CCO"] * 9})
        full = self.run_predict(frame, None, top_k=None, include_scores=True)
        for chunk_size in (1, 2, 5, 20):
            top = self.run_predict(frame, None, top_k=4, include_scores=True, chunk_size=chunk_size)
            pd.testing.assert_frame_equal(
                top, full.head(4).reset_index(drop=True), check_exact=True
            )
        self.assertEqual(full.Input_Index.tolist(), [5, 6, 1, 2, 8, 4, 0, 7, 3])

    def test_saturated_sigmoid_ties_use_input_order(self):
        self.set_logits([-120, 100, 120, -100, 80])
        frame = pd.DataFrame({"Smiles": ["CCO"] * 5})
        result = self.run_predict(frame, None, top_k=None, include_scores=True, chunk_size=2)
        self.assertEqual(result.Input_Index.tolist(), [1, 2, 4, 0, 3])
        self.assertEqual(result.SIREN_score.iloc[:3].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(result.SIREN_score.iloc[-1], 0.0)

    def test_invalid_rows_are_excluded_before_selection(self):
        self.set_logits([1, 100, 3, 200, 2])
        frame = pd.DataFrame({"Smiles": ["CCO", "bad", "CC", "bad", "CCC"]})
        result = self.run_predict(frame, None, top_k=2, chunk_size=2)
        self.assertEqual(result.Input_Index.tolist(), [2, 4])
        self.assertEqual(len(self.pp.failed_records), 2)
        result = self.run_predict(frame, None, top_k=99)
        self.assertEqual(len(result), 3)

    def test_invalid_top_k_rejected_before_encoding(self):
        frame = pd.DataFrame({"Smiles": ["CCO"]})
        with patch.object(self.pp, "encode_rna") as encode:
            for value in (0, -1, 1.5, True):
                with self.assertRaises(ValueError):
                    self.run_predict(frame, None, top_k=value)
            encode.assert_not_called()

    def test_candidate_storage_is_bounded(self):
        self.set_logits(np.arange(151))
        sizes = []

        def select(frame, k):
            sizes.append(len(frame))
            return rank_candidates(frame, k)

        with patch("SIREN.prediction.rank_candidates", side_effect=select):
            result = self.run_predict(
                pd.DataFrame({"Smiles": ["CCO"] * 151}), None, top_k=7, chunk_size=13
            )
        self.assertEqual(len(result), 7)
        self.assertLessEqual(max(sizes), 20)

    def test_ranked_csv_can_include_reference_scores(self):
        self.set_logits([1, 3, 2])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "top.csv"
            result = self.run_predict(
                pd.DataFrame({"Smiles": ["CCO"] * 3}), out, top_k=1, include_scores=True
            )
            self.assertEqual(result.Input_Index.tolist(), [1])
            self.assertIn("SIREN_score", pd.read_csv(out).columns)


if __name__ == "__main__":
    unittest.main()
