from __future__ import annotations

import pytest

from backend.model_paths import ModelPaths, get_model_root, is_nonempty_file


def test_model_paths_resolve_overridden_root_and_expected_module_artifacts(tmp_path):
    paths = ModelPaths(tmp_path)

    assert paths.root == tmp_path.resolve()
    assert paths.vision_vit == tmp_path / "vision" / "vit_full_finetuned_opset17.onnx"
    assert paths.audio_ser == tmp_path / "audio" / "urdu_ser_mindcare_opset17.onnx"
    assert paths.text_reranker_dir == tmp_path / "text" / "reranker"
    assert get_model_root(tmp_path) == tmp_path.resolve()


def test_model_artifact_check_requires_nonempty_files_and_names_lfs_recovery(tmp_path):
    paths = ModelPaths(tmp_path)
    empty_model = paths.vision_vit
    empty_model.parent.mkdir(parents=True)
    empty_model.touch()

    assert not is_nonempty_file(empty_model)
    with pytest.raises(FileNotFoundError, match=r"git lfs pull"):
        paths.require_files([empty_model])

    empty_model.write_bytes(b"onnx-placeholder")
    assert is_nonempty_file(empty_model)
    paths.require_files([empty_model])
