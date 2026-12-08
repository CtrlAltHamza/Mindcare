from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf


def pytest_addoption(parser):
    parser.addoption(
        "--audio-file",
        action="store",
        default=None,
        help="WAV file path for the dynamic audio pipeline contract test",
    )


@pytest.fixture
def generated_audio_files(tmp_path):
    sample_rate = 16_000
    duration = 2.0
    time = np.arange(int(sample_rate * duration), dtype=np.float32) / sample_rate
    voiced = (
        0.18 * np.sin(2 * np.pi * 140 * time)
        + 0.08 * np.sin(2 * np.pi * 280 * time)
    ) * (0.65 + 0.35 * np.sin(2 * np.pi * 2 * time) ** 2)
    rng = np.random.default_rng(42)
    signals = {
        "voiced": voiced,
        "quiet": voiced * 0.015,
        "silent": np.zeros_like(time),
        "noise": rng.normal(0.0, 0.12, size=time.shape).astype(np.float32),
    }
    paths = {}
    for label, signal in signals.items():
        path = tmp_path / (label + ".wav")
        sf.write(path, signal, sample_rate, subtype="PCM_16")
        paths[label] = path
    return paths


@pytest.fixture
def five_synthetic_images(tmp_path):
    rng = np.random.default_rng(2026)
    paths = []
    for index in range(5):
        image = np.full((256, 256, 3), 24 + index * 24, dtype=np.uint8)
        if index == 0:
            cv2.circle(image, (128, 112), 54, (180, 170, 150), -1)
            cv2.circle(image, (108, 104), 6, (20, 20, 20), -1)
            cv2.circle(image, (148, 104), 6, (20, 20, 20), -1)
            cv2.ellipse(image, (128, 140), (22, 10), 0, 0, 180, (20, 20, 20), 3)
        elif index == 1:
            image[:] = 0
        elif index == 2:
            image = rng.integers(0, 256, size=image.shape, dtype=np.uint8)
        elif index == 3:
            cv2.rectangle(image, (40, 40), (216, 216), (220, 180, 120), -1)
        else:
            cv2.circle(image, (128, 128), 76, (80, 140, 210), -1)
            cv2.line(image, (72, 128), (184, 128), (0, 0, 0), 5)
        path = tmp_path / ("image_{:02d}.png".format(index + 1))
        assert cv2.imwrite(str(path), image)
        paths.append(path)
    return paths


@pytest.fixture
def synthetic_video_path(tmp_path):
    path = tmp_path / "short_synthetic.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (160, 120),
    )
    if not writer.isOpened():
        writer.release()
        pytest.skip("OpenCV MP4 encoder is unavailable")
    try:
        for index in range(8):
            frame = np.full((120, 160, 3), 30 + index * 12, dtype=np.uint8)
            cv2.circle(frame, (80, 58), 25, (180, 150, 120), -1)
            writer.write(frame)
    finally:
        writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


@pytest.fixture
def dynamic_audio_path(request, generated_audio_files):
    configured = request.config.getoption("--audio-file")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            pytest.fail("--audio-file does not exist: {}".format(path))
        return path
    return generated_audio_files["voiced"]
