import copy
import json

import pytest

from llmcosolver.equiangular_eval import inference_config, select_manifest, verify_files
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_probes import digest


def test_selecting_frontier_preserves_fixed_case_protocols():
    fixed = {"id": "fixed", "root_id": "fixed-root", "cohort": "ood", "seed": 17}
    manifest = {"search": {"expansions": 1024}, "search_by_cohort": {"ood": {"expansions": 2048}},
                "cases": [fixed, *[{"id": str(i), "cohort": "ood_frontier", "rotation_slot": i} for i in range(4)]]}
    original = copy.deepcopy(manifest)
    selected = select_manifest(manifest, ["ood", "ood_frontier"], 2)
    assert selected["cases"] == [fixed, manifest["cases"][3]]
    assert selected["search_by_cohort"]["ood"]["expansions"] == 2048
    assert selected["parent_manifest_sha256"] == digest(manifest)
    assert manifest == original
    with pytest.raises(ValueError, match="absent"):
        select_manifest(manifest, ["validation"], 0)


def test_artifact_verification_rejects_corruption_and_path_escape(tmp_path):
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"weights")
    manifest = {"files": {"weights.bin": {"bytes": 7, "sha256": file_digest(weights)}}}
    (tmp_path / "release.json").write_text(json.dumps(manifest))
    assert verify_files(tmp_path) == manifest
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify_files(tmp_path)
    manifest["files"] = {"../outside": {"bytes": 0, "sha256": ""}}
    (tmp_path / "release.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="escapes"):
        verify_files(tmp_path)


def test_preflight_requires_the_backend_logprob_checks_before_gpu_work():
    config = dict(context=8192, new_tokens=32, candidate_limit=64, vllm={})
    with pytest.raises(ValueError, match="logprob_mean_tolerance"):
        inference_config({"inference": config})
    config.update(logprob_check_examples=4, logprob_mean_tolerance=0.1)
    assert inference_config({"inference": config}) == config
