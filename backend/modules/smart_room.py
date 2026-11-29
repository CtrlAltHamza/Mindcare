"""
backend/modules/smart_room.py — Multi-Modal Session Orchestrator (v4).
Grid perceptual-hash scene-change detection + cooldown + keep-alive + PyAV/ffmpeg audio extraction.
"""
import datetime as _dt
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np

from modules.image_emotion.predictor import predict_frame
from modules.image_emotion.tracker import PersonTracker
from modules.image_emotion.config import (
    TRACK_IOU_MATCH_THRESHOLD,
    TRACK_MAX_MISSED_FRAMES,
    TRACK_HISTORY_WINDOW,
    DIAGNOSTIC_DISCLAIMER as VIDEO_DISCLAIMER,
)
from modules.audio_emotion.predictor import get_window_at_timestamp
from modules.audio_emotion.config import (
    AUDIO_WINDOW_SEC,
    DIAGNOSTIC_DISCLAIMER as AUDIO_DISCLAIMER,
)

logger = logging.getLogger("mindcare.smart_room")

SUPPORTED_VIDEO_FORMATS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SESSIONS_ROOT = os.environ.get("MINDCARE_SESSIONS_DIR", "./smart_room_sessions")


class SmartRoomError(RuntimeError):
    """Raised for unrecoverable video/audio setup failures."""


def _perceptual_hash(frame_bgr: np.ndarray, hash_size: int = 8) -> int:
    small_gray = cv2.resize(
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (hash_size, hash_size)
    )
    avg = small_gray.mean()
    bits = (small_gray.flatten() > avg).astype(np.uint8)
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def _hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _grid_perceptual_hashes(
    frame_bgr: np.ndarray,
    rows: int = 4,
    cols: int = 4,
    hash_size: int = 8,
) -> List[int]:
    h, w = frame_bgr.shape[:2]
    if h == 0 or w == 0:
        return []
    hashes: List[int] = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = int(r * h / rows), int((r + 1) * h / rows)
            x0, x1 = int(c * w / cols), int((c + 1) * w / cols)
            cell = frame_bgr[y0:y1, x0:x1]
            hashes.append(_perceptual_hash(cell, hash_size) if cell.size else 0)
    return hashes


def _max_cell_hamming(hashes_a: List[int], hashes_b: List[int]) -> int:
    if not hashes_a or not hashes_b or len(hashes_a) != len(hashes_b):
        return 0
    return max(_hamming_distance(a, b) for a, b in zip(hashes_a, hashes_b))


@dataclass
class SessionWorkspace:
    session_id: str
    root_dir: str
    audio_wav_path: str
    keep_files: bool = False

    def cleanup(self):
        if not self.keep_files and os.path.isdir(self.root_dir):
            shutil.rmtree(self.root_dir, ignore_errors=True)


def create_session_workspace(keep_files: bool = False) -> SessionWorkspace:
    os.makedirs(SESSIONS_ROOT, exist_ok=True)
    session_id = uuid.uuid4().hex[:12]
    root_dir = os.path.join(SESSIONS_ROOT, session_id)
    os.makedirs(root_dir, exist_ok=True)
    return SessionWorkspace(
        session_id=session_id,
        root_dir=root_dir,
        audio_wav_path=os.path.join(root_dir, "audio_track.wav"),
        keep_files=keep_files,
    )


def extract_audio_track(
    video_path: str, out_wav_path: str, sample_rate: int = 16000
) -> bool:
    """Extract mono 16kHz WAV using PyAV (bundled with faster-whisper) with ffmpeg CLI fallback."""
    try:
        import av
        import soundfile as sf

        container = av.open(video_path)
        try:
            if not [s for s in container.streams if s.type == "audio"]:
                return False
            resampler = av.audio.resampler.AudioResampler(
                format="flt", layout="mono", rate=sample_rate
            )
            chunks = []
            for frame in container.decode(audio=0):
                for out_frame in resampler.resample(frame):
                    arr = out_frame.to_ndarray()
                    if arr.ndim > 1:
                        arr = arr.mean(axis=0)
                    chunks.append(arr.astype(np.float32))
            for out_frame in resampler.resample(None):
                arr = out_frame.to_ndarray()
                if arr.ndim > 1:
                    arr = arr.mean(axis=0)
                chunks.append(arr.astype(np.float32))
        finally:
            container.close()
        if chunks:
            wav_arr = np.concatenate(chunks)
            if wav_arr.size >= 4000:
                sf.write(out_wav_path, wav_arr, sample_rate)
                return True
    except Exception as exc:
        logger.debug("PyAV demux fallback to ffmpeg CLI: %s", exc)

    if shutil.which("ffmpeg") is None:
        return False

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        out_wav_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return (
        proc.returncode == 0
        and os.path.exists(out_wav_path)
        and os.path.getsize(out_wav_path) >= 44
    )


def _has_audio_stream(video_path: str) -> Optional[bool]:
    try:
        import av

        container = av.open(video_path)
        try:
            return any(stream.type == "audio" for stream in container.streams)
        finally:
            container.close()
    except Exception as exc:
        logger.debug("Could not inspect video audio streams: %s", exc)
        return None


@dataclass
class SmartRoomSession:
    video_path: str
    scene_change_hamming_threshold: int = 3
    keep_alive_interval_sec: float = 2.0
    min_gap_between_keeps_sec: float = 0.3
    grid_rows: int = 4
    grid_cols: int = 4
    audio_window_sec: float = AUDIO_WINDOW_SEC
    keep_workspace_files: bool = False

    def __post_init__(self):
        ext = os.path.splitext(self.video_path)[1].lower()
        if ext not in SUPPORTED_VIDEO_FORMATS:
            raise SmartRoomError(f"Unsupported video format '{ext}'.")
        if not os.path.exists(self.video_path):
            raise SmartRoomError(f"Video file not found: {self.video_path}")

    def run(self) -> Dict:
        workspace = create_session_workspace(keep_files=self.keep_workspace_files)
        try:
            return self._run_in_workspace(workspace)
        finally:
            workspace.cleanup()

    def _run_in_workspace(self, workspace: SessionWorkspace) -> Dict:
        audio_extract_error = None
        try:
            has_audio = extract_audio_track(self.video_path, workspace.audio_wav_path)
        except Exception as exc:
            has_audio = False
            audio_extract_error = str(exc)
            logger.warning("Video audio extraction failed: %s", exc)
        audio_stream_found = has_audio if has_audio else _has_audio_stream(self.video_path)
        audio_waveform, audio_sr = None, None
        audio_load_error = None
        if has_audio:
            try:
                import librosa

                audio_waveform, audio_sr = librosa.load(
                    workspace.audio_wav_path, sr=16000, mono=True
                )
            except Exception as exc:
                audio_load_error = str(exc)
                logger.warning("Extracted video audio could not be decoded: %s", exc)

        def process_frames(frames, native_fps: float, duration_hint: float = 0.0) -> Dict:
            tracker = PersonTracker(
                iou_threshold=TRACK_IOU_MATCH_THRESHOLD,
                max_missed_frames=TRACK_MAX_MISSED_FRAMES,
                history_window=TRACK_HISTORY_WINDOW,
            )
            observations: List[dict] = []
            prev_hashes: Optional[List[int]] = None
            last_kept_ts = -1e9
            frames_decoded = faces_detected_frames = 0
            blur_total = brightness_total = 0.0
            last_timestamp = 0.0
            rppg_frames = []
            rppg_timestamps = []
            next_rppg_timestamp = 0.0

            for frame_idx, timestamp_sec, frame in frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                blur_total += float(cv2.Laplacian(gray, cv2.CV_64F).var())
                brightness_total += float(gray.mean())
                frames_decoded += 1
                last_timestamp = max(last_timestamp, timestamp_sec)
                if timestamp_sec >= next_rppg_timestamp and len(rppg_frames) < 900:
                    from modules.image_emotion.rppg import resize_bounded

                    rppg_frames.append(resize_bounded(frame, 480))
                    rppg_timestamps.append(timestamp_sec)
                    next_rppg_timestamp = timestamp_sec + (1.0 / 15.0)
                current_hashes = _grid_perceptual_hashes(
                    frame, rows=self.grid_rows, cols=self.grid_cols
                )
                since_last_keep = timestamp_sec - last_kept_ts

                if prev_hashes is None:
                    is_scene_change = False
                else:
                    max_delta = _max_cell_hamming(current_hashes, prev_hashes)
                    is_scene_change = (
                        max_delta > self.scene_change_hamming_threshold
                        and since_last_keep >= self.min_gap_between_keeps_sec
                    )

                is_periodic_due = since_last_keep >= self.keep_alive_interval_sec
                if is_scene_change or is_periodic_due or prev_hashes is None:
                    trigger = (
                        "first_frame"
                        if prev_hashes is None
                        else ("scene_change" if is_scene_change else "periodic")
                    )
                    video_result = predict_frame(
                        frame, tracker=tracker, timestamp=timestamp_sec
                    )
                    if video_result.get("face_detected") or video_result.get("num_faces", 0):
                        faces_detected_frames += 1
                    audio_result = None
                    if audio_waveform is not None:
                        audio_result = get_window_at_timestamp(
                            audio_waveform,
                            audio_sr,
                            center_sec=timestamp_sec,
                            window_sec=self.audio_window_sec,
                        )
                    observations.append(
                        {
                            "frame_index": frame_idx,
                            "timestamp_sec": round(timestamp_sec, 3),
                            "trigger": trigger,
                            "video": video_result,
                            "audio": audio_result,
                        }
                    )
                    last_kept_ts = timestamp_sec

                prev_hashes = current_hashes

            duration = max(duration_hint, last_timestamp + (1.0 / native_fps if frames_decoded else 0.0))
            rppg_started = time.perf_counter()
            if duration < 6.0:
                rppg_result = {"available": False, "reason": "video_too_short (<6s)"}
            elif faces_detected_frames == 0:
                rppg_result = {"available": False, "reason": "no_face_detected"}
            else:
                try:
                    from modules.image_emotion.rppg import estimate_rppg_hrv

                    sample_span = rppg_timestamps[-1] - rppg_timestamps[0]
                    sample_fps = (
                        (len(rppg_timestamps) - 1) / sample_span
                        if sample_span > 0
                        else 15.0
                    )
                    rppg_result = estimate_rppg_hrv(rppg_frames, fps=sample_fps)
                except Exception as exc:
                    logger.warning("SmartRoom rPPG analysis failed: %s", exc)
                    rppg_result = {"available": False, "reason": f"estimation_error: {exc}"}
            return {
                "native_fps": native_fps,
                "duration_sec": duration,
                "frames_decoded": frames_decoded,
                "faces_detected_frames": faces_detected_frames,
                "blur_score": blur_total / frames_decoded if frames_decoded else 0.0,
                "brightness_mean": brightness_total / frames_decoded if frames_decoded else 0.0,
                "rppg": rppg_result,
                "rppg_ms": round((time.perf_counter() - rppg_started) * 1000),
                "observations": observations,
            }

        decoded = None
        try:
            import av

            container = av.open(self.video_path)
            try:
                video_stream = next(stream for stream in container.streams if stream.type == "video")
                native_fps = float(video_stream.average_rate or video_stream.base_rate or 30.0)
                if not np.isfinite(native_fps) or native_fps <= 0:
                    native_fps = 30.0
                duration_hint = (
                    float(video_stream.duration * video_stream.time_base)
                    if video_stream.duration and video_stream.time_base
                    else 0.0
                )
                rotation = int(float(video_stream.metadata.get("rotate", 0))) % 360

                def pyav_frames():
                    for frame_idx, video_frame in enumerate(container.decode(video=video_stream.index)):
                        timestamp_sec = (
                            float(video_frame.pts * video_frame.time_base)
                            if video_frame.pts is not None and video_frame.time_base
                            else float(video_frame.time or frame_idx / native_fps)
                        )
                        frame = video_frame.to_ndarray(format="bgr24")
                        if rotation == 90:
                            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                        elif rotation == 180:
                            frame = cv2.rotate(frame, cv2.ROTATE_180)
                        elif rotation == 270:
                            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        yield frame_idx, timestamp_sec, frame

                decoded = process_frames(pyav_frames(), native_fps, duration_hint)
            finally:
                container.close()
        except Exception as exc:
            logger.warning("PyAV video decode failed; falling back to OpenCV: %s", exc)

        if decoded is not None and decoded["frames_decoded"] == 0:
            decoded = None
        if decoded is None:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                cap.release()
                raise SmartRoomError(f"Could not open video: {self.video_path}")
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if not np.isfinite(native_fps) or native_fps <= 0:
                native_fps = 30.0

            def opencv_frames():
                frame_idx = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    yield frame_idx, frame_idx / native_fps, frame
                    frame_idx += 1

            try:
                decoded = process_frames(opencv_frames(), native_fps)
            finally:
                cap.release()

        frame_idx = decoded["frames_decoded"]
        native_fps = decoded["native_fps"]
        duration_sec = decoded["duration_sec"]
        observations = decoded["observations"]
        summary = self._summarize(observations)
        diagnostics: List[str] = []
        if audio_extract_error:
            diagnostics.append(f"Audio could not be extracted: {audio_extract_error}")
        if audio_load_error:
            diagnostics.append(f"Audio stream found but could not be decoded: {audio_load_error}")
        if duration_sec < 0.8:
            diagnostics.append("Video too short (<0.8s)")
        if decoded["frames_decoded"] == 0:
            diagnostics.append("No video frames could be decoded")
        if decoded["faces_detected_frames"] == 0:
            diagnostics.append("No face detected in any sampled frame — check camera framing or lighting")
        if decoded["brightness_mean"] < 50 or decoded["blur_score"] < 60:
            diagnostics.append("Low lighting or motion blur detected")
        if audio_stream_found is False:
            diagnostics.append("No audio stream found in video")
        elif not has_audio and not audio_extract_error:
            diagnostics.append("Audio stream could not be extracted or verified")
        elif audio_waveform is not None and audio_waveform.size:
            rms = float(np.sqrt(np.mean(audio_waveform.astype(np.float64) ** 2)))
            if rms < 0.003:
                diagnostics.append("Audio silent or very low volume")

        return {
            "status": "success",
            "session_id": workspace.session_id,
            "video_path": self.video_path,
            "duration_sec": round(duration_sec, 2),
            "native_fps": round(native_fps, 2),
            "has_audio": audio_waveform is not None,
            "audio_stream_found": audio_stream_found,
            "num_frames_total": frame_idx,
            "frames_decoded": decoded["frames_decoded"],
            "blur_score": round(decoded["blur_score"], 2),
            "brightness_mean": round(decoded["brightness_mean"], 2),
            "faces_detected_frames": decoded["faces_detected_frames"],
            "rppg": decoded["rppg"],
            "rppg_ms": decoded["rppg_ms"],
            "diagnostics": diagnostics,
            "num_observations": len(observations),
            "frames_skipped_redundant": max(0, frame_idx - len(observations)),
            "observations": observations,
            "summary": summary,
            "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "video_disclaimer": VIDEO_DISCLAIMER,
            "audio_disclaimer": AUDIO_DISCLAIMER,
            "is_diagnosis": False,
        }

    @staticmethod
    def _summarize(observations: List[dict]) -> Dict:
        video_by_track: Dict[int, Dict[str, int]] = {}
        audio_tone_counts: Dict[str, int] = {}
        audio_windows_seen = 0

        for obs in observations:
            v = obs.get("video") or {}
            if v.get("face_detected"):
                tid = v.get("track_id", 0)
                emotion = v.get("emotion")
                if emotion:
                    video_by_track.setdefault(tid, {})
                    video_by_track[tid][emotion] = (
                        video_by_track[tid].get(emotion, 0) + 1
                    )
            a = obs.get("audio")
            if a and a.get("status") == "success":
                audio_windows_seen += 1
                tone = a.get("primary_tone")
                if tone:
                    audio_tone_counts[tone] = audio_tone_counts.get(tone, 0) + 1

        video_summary = {}
        for tid, counts in video_by_track.items():
            total = sum(counts.values()) or 1
            video_summary[tid] = {
                "num_observations": total,
                "emotion_distribution": {
                    k: round(v / total, 3) for k, v in counts.items()
                },
                "dominant_emotion": max(counts, key=counts.get),
            }

        audio_summary = None
        if audio_windows_seen and audio_tone_counts:
            total = sum(audio_tone_counts.values())
            dom = max(audio_tone_counts, key=audio_tone_counts.get)
            audio_summary = {
                "num_windows_analyzed": audio_windows_seen,
                "tone_distribution": {
                    k: round(v / total, 3) for k, v in audio_tone_counts.items()
                },
                "dominant_tone": dom,
                "dominant_emotion": dom.lower(),
                "emotion_distribution": {
                    k.lower(): round(v / total, 3)
                    for k, v in audio_tone_counts.items()
                },
            }

        return {"video_by_track": video_summary, "audio_overall": audio_summary}


def analyze_video(
    video_path: str,
    scene_change_hamming_threshold: int = 3,
    keep_alive_interval_sec: float = 2.0,
    keep_workspace_files: bool = False,
) -> Dict:
    return SmartRoomSession(
        video_path=video_path,
        scene_change_hamming_threshold=scene_change_hamming_threshold,
        keep_alive_interval_sec=keep_alive_interval_sec,
        keep_workspace_files=keep_workspace_files,
    ).run()