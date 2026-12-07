import numpy as np

from backend.modules.image_emotion import model


def test_onnx_models_receive_training_matched_normalization(monkeypatch):
    rgb_pixel = np.array([64, 128, 192], dtype=np.uint8)
    crop_bgr = np.broadcast_to(rgb_pixel[::-1], (137, 291, 3)).copy()
    pil = model.preprocess_crop(crop_bgr)
    assert pil.size == (224, 224)

    captured = {}

    def run_session(session, tensor):
        captured[session] = tensor.copy()
        return np.tile([[0.8, 0.1, 0.02, 0.02, 0.02, 0.02, 0.02]], (len(tensor), 1))

    monkeypatch.setattr(model, "_run_onnx_session", run_session)
    monkeypatch.setattr(model, "USE_TTA_FLIP", False)
    model._classify_with_onnx([crop_bgr], "vit", "convnext")

    assert captured["vit"].shape == captured["convnext"].shape == (1, 3, 224, 224)
    assert captured["vit"].dtype == captured["convnext"].dtype == np.float32
    rgb = rgb_pixel.astype(np.float32) / 255.0
    vit_expected = (rgb - np.asarray(model.FACE_IMAGE_MEAN)) / np.asarray(model.FACE_IMAGE_STD)
    convnext_expected = (
        rgb - np.asarray(model.ONNX_CONVNEXT_IMAGE_MEAN)
    ) / np.asarray(model.ONNX_CONVNEXT_IMAGE_STD)
    np.testing.assert_allclose(captured["vit"][0, :, 0, 0], vit_expected, atol=1e-6)
    np.testing.assert_allclose(captured["convnext"][0, :, 0, 0], convnext_expected, atol=1e-6)
