
"""Train an offline Urdu speech-emotion probe without using manifest test clips."""

import csv
import os
import sys
from pathlib import Path

import joblib
import librosa
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model


LABELS = ["angry", "happy", "neutral", "sad"]

LABEL_BY_FOLDER = {
    "angry": "angry",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
}

SAMPLE_RATE = 16000

ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]
if os.fspath(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, os.fspath(BACKEND_DIR))


def _model_paths():
    from model_paths import ModelPaths

    return ModelPaths()

TEST_MANIFEST = ROOT / "eval" / "datasets" / "manifests" / "audio_urdser_test.csv"
DATASET_DIR = ROOT / "uploads" / "UrduSER"
BACKBONE_DIR = ROOT / "models" / "audio"
OUTPUT_PATH = _model_paths().audio_probe


def _path_key(path_str: str) -> str:
    return os.path.normcase(os.path.abspath(path_str))


def read_test_paths(manifest_path: Path = TEST_MANIFEST, root: Path = ROOT) -> set:
    paths = set()

    if not manifest_path.exists():
        return paths

    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = row.get("input") or row.get("path")

            if p:
                path = Path(p)
                if not path.is_absolute():
                    path = root / path
                paths.add(
                    _path_key(os.fspath(path))
                )

    return paths


def load_test_manifest_paths(manifest_path: Path = TEST_MANIFEST) -> set:
    return read_test_paths(manifest_path, ROOT)


def load_backbone(backbone_dir: Path = BACKBONE_DIR, device=None):
    """Load Wav2Vec2 backbone and feature extractor for both training and inference."""

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        os.fspath(backbone_dir),
        local_files_only=True,
    )

    backbone = (
        Wav2Vec2Model.from_pretrained(
            os.fspath(backbone_dir),
            local_files_only=True,
        )
        .to(device)
        .eval()
    )

    return {
        "backbone": backbone,
        "feature_extractor": feature_extractor,
        "device": device,
    }


def augment_waveform(signal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild Gaussian noise + time-masking augmentation for training clips."""

    aug = signal.copy()

    aug = aug + rng.normal(
        0.0,
        0.004,
        size=aug.shape,
    ).astype(np.float32)

    mask_len = min(int(0.10 * SAMPLE_RATE), aug.size // 5)

    if mask_len > 0:
        start = int(
            rng.integers(0, max(1, aug.size - mask_len))
        )
        aug[start : start + mask_len] = 0.0

    return aug


def collect_training_files(dataset_dir: Path, test_paths: set):
    records = []
    excluded = 0

    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue

        label = LABEL_BY_FOLDER.get(path.parent.name.lower())

        if label is None:
            continue

        if _path_key(os.fspath(path)) in test_paths:
            excluded += 1
            continue

        records.append((path, label))

    return records, excluded


def extract_acoustic_features(waveform: np.ndarray) -> np.ndarray:
    signal = np.nan_to_num(
        np.asarray(waveform, dtype=np.float32).reshape(-1)
    )

    signal = signal - float(signal.mean()) if signal.size else signal

    if signal.size < 1024:
        signal = np.pad(signal, (0, 1024 - signal.size))

    hop_length = 256

    rms = librosa.feature.rms(
        y=signal,
        frame_length=1024,
        hop_length=hop_length,
    )[0]

    zcr = librosa.feature.zero_crossing_rate(
        signal,
        frame_length=1024,
        hop_length=hop_length,
    )[0]

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=SAMPLE_RATE,
        n_mfcc=13,
        n_fft=1024,
        hop_length=hop_length,
    )

    f0 = librosa.yin(
        signal,
        fmin=65,
        fmax=500,
        sr=SAMPLE_RATE,
        frame_length=1024,
        hop_length=hop_length,
    )

    spectral_centroid = librosa.feature.spectral_centroid(
        y=signal,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=hop_length,
    )[0]

    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=signal,
        sr=SAMPLE_RATE,
        n_fft=1024,
        hop_length=hop_length,
    )[0]

    frame_count = min(len(rms), len(f0))
    rms_for_f0 = rms[:frame_count]

    threshold = max(
        float(np.percentile(rms, 90)) * 0.1,
        1e-5,
    )

    voiced_f0 = f0[:frame_count][rms_for_f0 > threshold]

    if voiced_f0.size:
        f0_features = [
            float(np.mean(voiced_f0)),
            float(np.std(voiced_f0)),
            float(
                np.percentile(voiced_f0, 95)
                - np.percentile(voiced_f0, 5)
            ),
        ]
    else:
        f0_features = [0.0, 0.0, 0.0]

    active_frames = int(np.count_nonzero(rms > threshold))
    active_seconds = active_frames * hop_length / SAMPLE_RATE

    onsets = librosa.onset.onset_detect(
        y=signal,
        sr=SAMPLE_RATE,
        hop_length=hop_length,
        backtrack=False,
    )

    speech_rate = (
        float(len(onsets) / active_seconds)
        if active_seconds > 0
        else 0.0
    )

    mfcc_mean = mfcc.mean(axis=1).astype(np.float32)
    mfcc_std = mfcc.std(axis=1).astype(np.float32)

    delta_mfcc = librosa.feature.delta(mfcc).mean(axis=1).astype(
        np.float32
    )

    features = np.concatenate(
        (
            np.asarray(f0_features, dtype=np.float32),

            np.asarray(
                [
                    float(rms.mean()),
                    float(rms.std()),
                    float(zcr.mean()),
                    speech_rate,
                ],
                dtype=np.float32,
            ),

            mfcc_mean,
            mfcc_std,
            delta_mfcc,

            np.asarray(
                [
                    float(spectral_centroid.mean()),
                    float(spectral_rolloff.mean()),
                ],
                dtype=np.float32,
            ),
        )
    )

    return np.nan_to_num(
        features,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def extract_features(
    waveform: np.ndarray,
    backbone_bundle: dict,
) -> np.ndarray:
    """Extract top-4 Wav2Vec2 hidden layer pooled features + acoustic prosody features."""

    signal = np.nan_to_num(
        np.asarray(waveform, dtype=np.float32).reshape(-1)
    )

    if signal.size < 400:
        signal = np.pad(signal, (0, 400 - signal.size))

    max_samples = SAMPLE_RATE * 10

    if signal.size > max_samples:
        signal = signal[:max_samples]

    fe = backbone_bundle["feature_extractor"]
    model = backbone_bundle["backbone"]
    device = backbone_bundle["device"]

    inputs = fe(
        signal,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    input_values = inputs.input_values.to(device)

    attn_mask = inputs.get("attention_mask")

    if attn_mask is not None:
        attn_mask = attn_mask.to(device)

    with torch.no_grad():
        out = model(
            input_values,
            attention_mask=attn_mask,
            output_hidden_states=True,
        )

        # Average top 4 transformer layers (captures both prosody and phonetic cues)
        top_layers = (
            torch.stack(out.hidden_states[-4:], dim=0)
            .mean(dim=0)
            .squeeze(0)
        )

        mean_pool = top_layers.mean(dim=0)
        std_pool = top_layers.std(dim=0)
        max_pool = top_layers.max(dim=0).values

        neural_vec = (
            torch.cat(
                [mean_pool, std_pool, max_pool],
                dim=0,
            )
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    acoustic_vec = extract_acoustic_features(signal)

    combined = np.concatenate(
        [neural_vec, acoustic_vec],
        axis=0,
    )

    return np.nan_to_num(
        combined,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def _fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
) -> float:
    best_t, best_nll = 1.0, float("inf")

    for t in np.linspace(0.5, 5.0, 46):
        scaled = logits / t
        scaled -= scaled.max(axis=1, keepdims=True)

        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True)

        nll = -np.mean(
            np.log(
                np.clip(
                    probs[np.arange(len(y_true)), y_true],
                    1e-7,
                    1.0,
                )
            )
        )

        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    return best_t


def main():
    test_paths = load_test_manifest_paths()

    records, excluded = collect_training_files(
        DATASET_DIR,
        test_paths,
    )

    if not records:
        raise RuntimeError(
            f"No WAV files found in {DATASET_DIR}"
        )

    print(
        f"Excluded {excluded} manifest test clips; "
        f"found {len(records)} training/validation WAVs."
    )

    bundle = load_backbone(BACKBONE_DIR)

    label_to_idx = {
        lbl: i
        for i, lbl in enumerate(LABELS)
    }

    raw_signals = []
    y_list = []
    groups = []

    for path, label in records:
        wav, _ = librosa.load(
            os.fspath(path),
            sr=SAMPLE_RATE,
            mono=True,
        )

        raw_signals.append(wav)
        y_list.append(label_to_idx[label])

        # Speaker ID is typically first token of UrduSER filename
        # (e.g. 10_1_1_01.wav -> 10)
        groups.append(path.stem.split("_")[0])

    y_arr = np.asarray(y_list, dtype=np.int64)
    groups_arr = np.asarray(groups)

    # Speaker-disjoint validation split if enough speakers exist
    if len(set(groups)) >= 5:
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=42,
        )

        train_idx, val_idx = next(
            splitter.split(
                raw_signals,
                y_arr,
                groups_arr,
            )
        )

    else:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=42,
        )

        train_idx, val_idx = next(
            splitter.split(
                raw_signals,
                y_arr,
            )
        )

    rng = np.random.default_rng(42)

    X_train = []
    y_train = []

    for i, idx in enumerate(train_idx, 1):
        sig = raw_signals[idx]
        lbl = y_arr[idx]

        X_train.append(
            extract_features(sig, bundle)
        )
        y_train.append(lbl)

        # Add 1 augmented copy per training sample
        X_train.append(
            extract_features(
                augment_waveform(sig, rng),
                bundle,
            )
        )
        y_train.append(lbl)

        if i % 250 == 0 or i == len(train_idx):
            print(
                f"Extracted {i}/{len(train_idx)} "
                "training clips (with augmentation)..."
            )

    X_val = np.vstack(
        [
            extract_features(raw_signals[idx], bundle)
            for idx in val_idx
        ]
    )

    y_val = y_arr[val_idx]

    X_train = np.vstack(X_train)
    y_train = np.asarray(y_train, dtype=np.int64)

    scaler = StandardScaler()

    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    weights = compute_class_weight(
        "balanced",
        classes=np.arange(len(LABELS)),
        y=y_train,
    )

    class_weight = {
        i: float(w)
        for i, w in enumerate(weights)
    }

    clf = LogisticRegression(
        C=0.25,
        max_iter=1500,
        class_weight=class_weight,
        random_state=42,
    )

    clf.fit(X_train_s, y_train)

    val_preds = clf.predict(X_val_s)

    val_acc = accuracy_score(y_val, val_preds)

    val_f1 = f1_score(
        y_val,
        val_preds,
        average="macro",
    )

    val_logits = clf.decision_function(X_val_s)

    temp = _fit_temperature(
        val_logits,
        y_val,
    )

    print(
        f"Speaker-disjoint validation accuracy: {val_acc:.4f}"
    )

    print(
        f"Speaker-disjoint validation macro-F1: {val_f1:.4f}"
    )

    print(
        f"Validation probability temperature: {temp:.4f}"
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        {
            "classifier": clf,
            "scaler": scaler,
            "labels": LABELS,
            "temperature": temp,
            "backbone_dir": os.fspath(BACKBONE_DIR),
        },
        OUTPUT_PATH,
    )

    print(
        f"Saved upgraded Urdu SER probe to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
