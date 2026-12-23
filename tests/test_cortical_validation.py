"""Standard-library integration checks using explicitly synthetic local fixtures.

These tests do not load a medical dataset, checkpoints, image libraries or CUDA.
The fixture CSVs and image/checkpoint decoys are deliberately not scientific data.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile, ZIP_DEFLATED


# Load only the stdlib runner, without importing the scientific package tree.
RUNNER_PATH = Path(__file__).resolve().parents[1] / "src/segmentation/experiments/cortical_validation.py"
MODULE_SPEC = importlib.util.spec_from_file_location("cortical_validation_stdlib_test_target", RUNNER_PATH)
runner = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(runner)


EXPECTED_AGGREGATES = {
    "H3b": {"overlap_summary.csv", "overlap_contrasts.csv"},
    "H4a.1": {"matched_summary.csv", "contrasts.csv", "coverage.csv",
               "feature_coverage.csv", "feature_dictionary.csv"},
    "G6h.3a": {"summary.csv", "contrasts.csv", "addition_summary.csv"},
}


def checksum(data):
    return hashlib.sha256(data).hexdigest()


class CorticalValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="kidney_validation_synthetic_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "synthetic_project"
        self.root.mkdir()
        self.producer = self.root / "src/segmentation/experiments/synthetic_producer.py"
        self.producer.parent.mkdir(parents=True)
        self.producer.write_text("# Synthetic unittest fixture, not an experiment producer.\n", encoding="utf-8")
        self.provenance = {
            "h1a_sha256": "1" * 64,
            "h1b_sha256": "2" * 64,
            "source_sha256": "3" * 64,
            "test_access": False,
            "exploratory": True,
            "prior_test_exposure": True,
            "seeds": [42, 123, 2026],
            "validation_images": 50,
            "paired_images": 49,
            "aggregation": "synthetic fixture metadata only",
            "code_sha256": {self.producer.name: checksum(self.producer.read_bytes())},
        }

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

    def reseal(self, folder):
        manifest = {
            path.relative_to(folder).as_posix(): checksum(path.read_bytes())
            for path in sorted(folder.rglob("*"))
            if path.is_file() and path != folder / "complete.json"
        }
        self.write_json(folder / "complete.json", {"sha256": manifest})

    def make_stage(self, stage, extras=None, protocol_overrides=None):
        """Construct a sealed synthetic result, not a claimed study execution."""
        spec = runner.SPEC[stage]
        folder = self.root / spec["output"]
        folder.mkdir(parents=True, exist_ok=True)
        protocol = dict(self.provenance, stage=spec["stage"],
                        models=runner.CAP_MODELS if stage == "capsule" else runner.MODELS)
        if stage == "quality":
            protocol["h3a_seal_sha256"] = "4" * 64
        elif stage == "profile":
            quality_marker = self.root / runner.SPEC["quality"]["output"] / "complete.json"
            protocol.update(
                h2b_seal_sha256="5" * 64,
                h3a_seal_sha256="4" * 64,
                h3b_seal_sha256=checksum(quality_marker.read_bytes()) if quality_marker.exists() else "6" * 64,
            )
        protocol.update(protocol_overrides or {})
        self.write_json(folder / "protocol.json", protocol)
        for filename in spec["files"]:
            (folder / filename).write_bytes(b"fixture,value\nsynthetic_only,0\n")
        for filename, data in (extras or {}).items():
            target = folder / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        self.reseal(folder)
        return folder

    def verifier(self, stage):
        return runner.verify_stage(self.root, stage)

    def callbacks(self):
        return {stage: Mock(side_effect=lambda stage=stage: self.make_stage(stage))
                for stage in runner.STAGES}

    def execute(self, stages, functions, cuda=True, mode="run", verifier=None, blockers=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.execute_plan(self.root, stages, functions, verifier or self.verifier,
                                       cuda, mode=mode, blockers=blockers)

    @staticmethod
    def statuses(outcomes):
        return {row["name"]: row["status"] for row in outcomes}

    def expected_bundle_names(self, stages):
        names = {"bundle_manifest.json", "run_report.json", "preflight.json"}
        for stage in stages:
            label = runner.SPEC[stage]["stage"]
            names.update(label + "/" + name for name in EXPECTED_AGGREGATES[label] | {"protocol.json"})
        return names

    def make_bundle(self, filename="synthetic_bundle.zip", stages=runner.STAGES):
        return runner.make_bundle(
            self.root, self.root / filename, stages,
            {"status": "synthetic_fixture", "test_pixels_read": False},
            {"scope": "synthetic fixture; no scientific execution"}, self.verifier,
        )

    def test_cpu_stages_complete_without_cuda_and_report_partial(self):
        functions = self.callbacks()
        outcomes = self.execute(runner.STAGES, functions, cuda=False)
        self.assertEqual(self.statuses(outcomes), {
            "quality": "completed", "profile": "completed", "capsule": "pending_cuda",
        })
        functions["quality"].assert_called_once_with()
        functions["profile"].assert_called_once_with()
        functions["capsule"].assert_not_called()
        self.assertEqual(runner.overall_status(outcomes, "run"), "partial")
        self.assertFalse((self.root / runner.SPEC["capsule"]["output"]).exists())

    def test_existing_capsule_verifies_without_cuda_or_replay(self):
        folder = self.make_stage("capsule")
        old_seal = (folder / "complete.json").read_bytes()
        callback = Mock(side_effect=AssertionError("Synthetic check: replay must not run"))
        verifier = Mock(side_effect=self.verifier)
        outcomes = self.execute(("capsule",), {"capsule": callback}, cuda=False, verifier=verifier)
        self.assertEqual(outcomes[0]["status"], "verified")
        callback.assert_not_called()
        verifier.assert_called_once_with("capsule")
        self.assertEqual((folder / "complete.json").read_bytes(), old_seal)

    def test_quality_failure_blocks_profile_but_not_independent_capsule(self):
        functions = self.callbacks()
        functions["quality"].side_effect = RuntimeError("Synthetic quality failure")
        outcomes = self.execute(runner.STAGES, functions)
        self.assertEqual(self.statuses(outcomes), {
            "quality": "failed", "profile": "blocked_dependency", "capsule": "completed",
        })
        self.assertEqual(outcomes[0]["error_type"], "RuntimeError")
        functions["profile"].assert_not_called()
        functions["capsule"].assert_called_once_with()
        self.assertEqual(runner.overall_status(outcomes, "run"), "partial")

    def test_partial_building_folder_is_preserved_and_never_accepted(self):
        folder = self.make_stage("quality", extras={"partial.txt": b"synthetic partial work\n"})
        building = folder.with_name(folder.name + ".building")
        folder.rename(building)
        before = {p.relative_to(building).as_posix(): p.read_bytes()
                  for p in building.rglob("*") if p.is_file()}
        functions = self.callbacks()
        outcomes = self.execute(("quality",), functions)
        self.assertEqual(outcomes[0]["status"], "incomplete_output")
        functions["quality"].assert_not_called()
        self.assertFalse(folder.exists())
        self.assertEqual(before, {p.relative_to(building).as_posix(): p.read_bytes()
                                  for p in building.rglob("*") if p.is_file()})
        with self.assertRaises(ValueError):
            runner.sealed_files(building)

    def test_missing_seal_is_not_a_completed_result(self):
        folder = self.make_stage("quality")
        (folder / "complete.json").unlink()
        with self.assertRaises(FileNotFoundError):
            runner.sealed_files(folder)

    def test_added_file_invalidates_complete_local_seal(self):
        folder = self.make_stage("quality")
        (folder / "unexpected.txt").write_text("synthetic addition", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing or additional"):
            runner.sealed_files(folder)

    def test_modified_aggregate_invalidates_complete_local_seal(self):
        folder = self.make_stage("quality")
        (folder / "overlap_summary.csv").write_bytes(b"fixture,value\nchanged_synthetic,1\n")
        with self.assertRaisesRegex(ValueError, "Changed sealed result"):
            runner.sealed_files(folder)

    def test_linked_seal_is_rejected_before_any_manifest_read(self):
        folder = self.make_stage("quality")
        marker = folder / "complete.json"
        external = self.root.parent / "synthetic_external_manifest.json"
        external.write_bytes(marker.read_bytes())
        marker.unlink()
        try:
            marker.symlink_to(external)
        except (OSError, NotImplementedError) as exc:
            self.skipTest("Symlinks unavailable in this test environment: " + str(exc))
        with patch.object(runner, "load", side_effect=AssertionError("A linked manifest must not be read")) as read:
            with self.assertRaises(ValueError):
                runner.sealed_files(folder)
            read.assert_not_called()

    def test_valid_seal_with_wrong_stage_is_rejected(self):
        folder = self.make_stage("quality", protocol_overrides={"stage": "H3a"})
        runner.sealed_files(folder)
        with self.assertRaisesRegex(ValueError, "Unexpected stage/cohort"):
            self.verifier("quality")

    def test_changed_source_provenance_is_rejected(self):
        self.make_stage("quality")
        runner.verify_stage(self.root, "quality", self.provenance)
        changed = dict(self.provenance, source_sha256="f" * 64)
        with self.assertRaisesRegex(ValueError, "source provenance differs"):
            runner.verify_stage(self.root, "quality", changed)

    def test_supporting_stage_seals_are_compared_and_reported(self):
        quality = self.make_stage("quality")
        self.make_stage("profile")
        quality_seals = {"h3a_seal_sha256": "4" * 64}
        profile_seals = {
            "h2b_seal_sha256": "5" * 64,
            "h3a_seal_sha256": "4" * 64,
            "h3b_seal_sha256": checksum((quality / "complete.json").read_bytes()),
        }
        info = runner.verify_stage(self.root, "quality", source_seals=quality_seals)
        self.assertEqual(info["input_seals"], quality_seals)
        info = runner.verify_stage(self.root, "profile", source_seals=profile_seals)
        self.assertEqual(info["input_seals"], profile_seals)
        for name in profile_seals:
            with self.subTest(changed_link=name):
                changed = dict(profile_seals)
                changed[name] = "f" * 64
                with self.assertRaises(ValueError):
                    runner.verify_stage(self.root, "profile", source_seals=changed)
        with self.assertRaises(ValueError):
            runner.verify_stage(self.root, "quality", source_seals={"h3a_seal_sha256": "f" * 64})

    def test_changed_producer_code_is_rejected_even_with_valid_result_seal(self):
        folder = self.make_stage("quality")
        self.producer.write_text("# Changed synthetic producer.\n", encoding="utf-8")
        runner.sealed_files(folder)
        with self.assertRaisesRegex(ValueError, "Changed producer code"):
            self.verifier("quality")

    def test_check_only_does_not_call_scientific_functions(self):
        functions = {stage: Mock(side_effect=AssertionError("Scientific callback called in check-only"))
                     for stage in runner.STAGES}
        verifier = Mock(side_effect=AssertionError("No result exists to verify in this synthetic check"))
        outcomes = self.execute(runner.STAGES, functions, mode="check", verifier=verifier)
        self.assertEqual({row["status"] for row in outcomes}, {"ready"})
        self.assertEqual(runner.overall_status(outcomes, "check"), "ready")
        for callback in functions.values():
            callback.assert_not_called()
        verifier.assert_not_called()

    def test_input_inspection_never_reads_pixels_or_traverses_a_dataset(self):
        # These are existence-only anchors. No real image or checkpoint is needed.
        for paths in runner.input_paths(runner.STAGES).values():
            for relative in paths:
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.name in {"val", "masks"}:
                    path.mkdir(exist_ok=True)
                else:
                    path.write_text("synthetic existence-only anchor\n", encoding="utf-8")
        sentinel = self.root / "dataset/test/image/synthetic_test.png"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_bytes(b"synthetic forbidden test-pixel sentinel; not an image")
        with patch.object(Path, "open", side_effect=AssertionError("Preflight must not read pixel/file bytes")):
            checks = runner.inspect_inputs(self.root, runner.STAGES)
        self.assertTrue(checks)
        self.assertTrue(all(row["status"] == "ok" for row in checks))
        self.assertTrue(all(Path(row["path"]).parts[0] == "results" for row in checks))
        self.assertTrue(all("test" not in Path(row["path"]).parts for row in checks))

    def test_aggregate_bundle_excludes_all_decoys_and_seals_exact_members(self):
        decoys = {
            "preview.png": b"synthetic non-image decoy",
            "gallery/case_001.png": b"synthetic non-image gallery decoy",
            "masks/native04/case_001.png": b"synthetic non-image mask decoy",
            "checkpoint.pth": b"synthetic non-checkpoint decoy",
            "cache/0.npy": b"synthetic non-array decoy",
        }
        decoys.update({name: b"filename,value\nsynthetic_case,0\n" for name in (
            "profile.csv", "errors.csv", "replay.csv", "metrics.csv", "sources.csv",
            "quality.csv", "regional_overlap.csv", "gallery.csv", "regions.csv",
        )})
        for stage in runner.STAGES:
            self.make_stage(stage, extras=decoys)
        info = self.make_bundle()
        path = Path(info["path"])
        manifest = runner.verify_bundle(path)
        with ZipFile(path) as bundle:
            names = set(bundle.namelist())
            self.assertEqual(names, self.expected_bundle_names(runner.STAGES))
            self.assertEqual(set(manifest["files"]), names - {"bundle_manifest.json"})
            for name, entry in manifest["files"].items():
                data = bundle.read(name)
                self.assertEqual(entry["sha256"], checksum(data))
                self.assertEqual(entry["size_bytes"], len(data))
        self.assertEqual(info["sha256"], checksum(path.read_bytes()))
        self.assertEqual(info["files"], len(names) - 1)
        self.assertEqual(len(manifest["sources"]), len(runner.STAGES))
        for source in manifest["sources"]:
            original = self.root / source["output"] / "complete.json"
            self.assertEqual(source["source_seal_sha256"], checksum(original.read_bytes()))
        self.assertFalse(path.with_suffix(path.suffix + ".building").exists())

    def test_bundle_verifier_rejects_adulterated_payload_and_extra_member(self):
        self.make_stage("quality")
        original = Path(self.make_bundle(stages=("quality",))["path"])
        with ZipFile(original) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        for change in ("payload", "extra"):
            with self.subTest(change=change):
                altered = dict(members)
                if change == "payload":
                    altered["H3b/overlap_summary.csv"] = b"changed synthetic aggregate"
                else:
                    altered["unlisted.png"] = b"synthetic non-image decoy"
                target = self.root / (change + ".zip")
                with ZipFile(target, "x", ZIP_DEFLATED) as archive:
                    for name, data in altered.items():
                        archive.writestr(name, data)
                with self.assertRaises(ValueError):
                    runner.verify_bundle(target)

    def test_collection_detects_source_changed_after_verification(self):
        folder = self.make_stage("quality")

        def racing_verifier(stage):
            info = self.verifier(stage)
            (folder / "overlap_summary.csv").write_bytes(b"changed after synthetic verification")
            return info

        target = self.root / "race.zip"
        with self.assertRaisesRegex(ValueError, "Source changed while collecting"):
            runner.make_bundle(self.root, target, ("quality",), {}, {}, racing_verifier)
        self.assertFalse(target.exists())

    def test_bundle_rejects_inconsistent_quality_profile_lineage_in_either_order(self):
        self.make_stage("quality")
        self.make_stage("profile", protocol_overrides={"h3b_seal_sha256": "f" * 64})
        # Each output is internally intact; the failure must concern their relationship.
        quality_info = self.verifier("quality")
        profile_info = self.verifier("profile")
        self.assertNotEqual(profile_info["input_seals"]["h3b_seal_sha256"],
                            quality_info["source_seal_sha256"])
        for stages in (("quality", "profile"), ("profile", "quality")):
            with self.subTest(stages=stages):
                filename = "lineage_" + "_".join(stages) + ".zip"
                with self.assertRaises(ValueError):
                    self.make_bundle(filename=filename, stages=stages)
                self.assertFalse((self.root / filename).exists())

    def test_collect_only_reports_lineage_mismatch_as_collection_failure(self):
        self.make_stage("quality")
        self.make_stage("profile", protocol_overrides={"h3b_seal_sha256": "f" * 64})
        report_dir = self.root / "synthetic_lineage_reports"
        report_dir.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            report, code = runner.run(self.root, ("quality", "profile"), "collect", report_dir)
        self.assertEqual(self.statuses(report["stages"]), {"quality": "verified", "profile": "verified"})
        self.assertEqual(report["collection"]["status"], "failed")
        self.assertEqual(code, 2)
        self.assertFalse((report_dir / "cortical_validation_bundle.zip").exists())

    def test_bundle_rejects_different_shared_ancestor_with_valid_direct_link(self):
        self.make_stage("quality")
        self.make_stage("profile", protocol_overrides={"h3a_seal_sha256": "f" * 64})
        quality_info = self.verifier("quality")
        profile_info = self.verifier("profile")
        self.assertEqual(profile_info["input_seals"]["h3b_seal_sha256"],
                         quality_info["source_seal_sha256"])
        self.assertNotEqual(profile_info["input_seals"]["h3a_seal_sha256"],
                            quality_info["input_seals"]["h3a_seal_sha256"])
        with self.assertRaises(ValueError):
            self.make_bundle(filename="shared_ancestor.zip", stages=("quality", "profile"))
        self.assertFalse((self.root / "shared_ancestor.zip").exists())

    def test_collect_only_is_independent_of_missing_quality_sources_and_libraries(self):
        # H4a.1/G13 are already complete. H3b and all scientific input data are absent.
        self.make_stage("profile")
        self.make_stage("capsule")
        report_dir = self.root / "synthetic_reports"
        report_dir.mkdir()
        forbidden_test = self.root / "dataset/test/image/synthetic_test.png"
        forbidden_test.parent.mkdir(parents=True)
        forbidden_test.write_bytes(b"synthetic forbidden test-pixel sentinel; not an image")
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            test_root = forbidden_test.parent.parent
            if path == test_root or test_root in path.parents:
                raise AssertionError("Collect-only attempted to read test pixels")
            return original_open(path, *args, **kwargs)

        with patch.object(runner, "inspect_environment", side_effect=AssertionError("Environment probing is forbidden in collect-only")) as env:
            with patch.object(runner, "inspect_inputs", side_effect=AssertionError("Input probing is forbidden in collect-only")) as inputs:
                with patch.object(runner.importlib, "import_module", side_effect=AssertionError("Scientific import is forbidden in collect-only")) as imports:
                    with patch.object(Path, "open", new=guarded_open):
                        with contextlib.redirect_stdout(io.StringIO()):
                            report, code = runner.run(self.root, runner.STAGES, "collect", report_dir)
        env.assert_not_called()
        inputs.assert_not_called()
        imports.assert_not_called()
        self.assertEqual(self.statuses(report["stages"]), {
            "quality": "missing_output", "profile": "verified", "capsule": "verified",
        })
        self.assertEqual(report["status"], "partial")
        self.assertEqual(code, 2)
        self.assertEqual(report["collection"]["status"], "completed")
        self.assertFalse(report["test_pixels_read"])
        with ZipFile(report["collection"]["path"]) as bundle:
            self.assertEqual(set(bundle.namelist()), self.expected_bundle_names(("profile", "capsule")))
        preflight = json.loads((report_dir / "preflight.json").read_text(encoding="utf-8"))
        self.assertIsNone(preflight["environment"])
        self.assertIsNone(preflight["archive"])
        self.assertEqual(preflight["inputs"], [])

    def test_unsafe_archive_member_paths_are_rejected(self):
        for member in ("../escape.csv", "/absolute.csv", "./file.csv", "a//b.csv",
                       "a\\b.csv", "C:/outside.csv", "bad\x00name.csv"):
            with self.subTest(member=member):
                with self.assertRaises(ValueError):
                    runner.safe_member(member)


if __name__ == "__main__":
    unittest.main()
