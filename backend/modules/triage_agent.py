"""Deterministic, quality-aware routing for multimodal behavioral indicators."""
from __future__ import annotations

import logging
import time
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("mindcare.triage_agent")


class MultimodalTriageAgent:
    """Runs only tools whose input preconditions have been met."""

    def __init__(self, tools: Optional[Dict[str, Callable]] = None):
        self.tools = tools or {}

    def _invoke(self, name: str, *args, **kwargs):
        tool = self.tools.get(name)
        if tool is None:
            raise RuntimeError(f"{name} tool is not configured")
        return tool(*args, **kwargs)

    def probe_media(self, video_path: str, audio_path: Optional[str] = None,
                    typed_text: str = "") -> dict:
        return self._invoke(
            "probe_media",
            video_path=video_path,
            audio_path=audio_path,
            typed_text=typed_text,
        )

    def run_vision_tool(self, video_path: str, probe: dict) -> dict:
        return self._invoke("run_vision_tool", video_path=video_path, probe=probe)

    def run_audio_asr_tool(self, probe: dict, asr: bool, asset_id: Optional[str]) -> dict:
        return self._invoke(
            "run_audio_asr_tool",
            probe=probe,
            asr=asr,
            asset_id=asset_id,
        )

    def run_text_emotion_tool(self, text: str, language: str) -> dict:
        return self._invoke("run_text_emotion_tool", text=text, language=language)

    def run_crisis_safety_tool(self, typed_text: str, transcript: str) -> dict:
        tool = self.tools.get("run_crisis_safety_tool")
        if tool:
            return tool(typed_text=typed_text, transcript=transcript)
        from modules.safety.crisis import detect

        return detect(typed_text, extra_texts=[transcript] if transcript else [])

    def run_rag_tool(self, query: str) -> dict:
        return self._invoke("run_rag_tool", query=query)

    def plan_and_execute(
        self,
        video_path: str,
        audio_path: Optional[str] = None,
        typed_text: str = "",
        asr: bool = True,
        asset_id: Optional[str] = None,
        rag_query: Optional[str] = None,
    ) -> dict:
        trace: List[dict] = []
        diagnostics: List[str] = []

        def skipped(step: str, tool: str, reason: str) -> None:
            trace.append(
                {"step": step, "tool": tool, "status": "skipped", "reason": reason, "ms": 0}
            )

        def execute(
            step: str,
            tool: str,
            function: Callable,
            *args,
            trace_reason: str = "Input preconditions passed",
            **kwargs,
        ):
            started = time.perf_counter()
            try:
                result = function(*args, **kwargs)
                elapsed = round((time.perf_counter() - started) * 1000)
                if result is None:
                    reason = f"{tool} returned no result"
                    trace.append(
                        {"step": step, "tool": tool, "status": "warning", "reason": reason, "ms": elapsed}
                    )
                    diagnostics.append(reason)
                    return None
                trace.append(
                    {"step": step, "tool": tool, "status": "executed", "reason": trace_reason, "ms": elapsed}
                )
                return result
            except Exception as exc:
                elapsed = round((time.perf_counter() - started) * 1000)
                reason = f"{tool} could not run: {exc}"
                logger.warning("%s", reason, exc_info=True)
                trace.append(
                    {"step": step, "tool": tool, "status": "warning", "reason": reason, "ms": elapsed}
                )
                diagnostics.append(reason)
                return None

        probe = execute(
            "probe_media", "probe_media", self.probe_media, video_path, audio_path, typed_text,
            trace_reason="Video, audio, and text input quality were checked",
        )
        probe = probe if isinstance(probe, dict) else {}
        smart_room = probe.get("smart_room") or {}
        diagnostics.extend(item for item in probe.get("diagnostics", []) if isinstance(item, str) and item)
        diagnostics.extend(
            item for item in smart_room.get("diagnostics", []) if isinstance(item, str) and item
        )

        decoded_frames = int(smart_room.get("frames_decoded", smart_room.get("num_frames_total", 0)) or 0)
        duration_sec = float(smart_room.get("duration_sec", 0.0) or 0.0)
        faces_detected = int(smart_room.get("faces_detected_frames", 0) or 0) > 0
        if duration_sec < 6.0:
            skipped("rppg", "rPPG", "Video is shorter than 6 seconds")
        elif not faces_detected:
            skipped("rppg", "rPPG", "No face was detected in sampled frames")
        else:
            rppg_result = smart_room.get("rppg")
            if isinstance(rppg_result, dict) and rppg_result.get("available"):
                trace.append(
                    {
                        "step": "rppg",
                        "tool": "rPPG",
                        "status": "executed",
                        "reason": "Video duration and face-presence checks passed",
                        "ms": int(smart_room.get("rppg_ms", 0) or 0),
                    }
                )
            elif isinstance(rppg_result, dict):
                reason = f"rPPG signal could not be estimated: {rppg_result.get('reason', 'quality check failed')}"
                trace.append(
                    {
                        "step": "rppg",
                        "tool": "rPPG",
                        "status": "warning",
                        "reason": reason,
                        "ms": int(smart_room.get("rppg_ms", 0) or 0),
                    }
                )
                diagnostics.append(reason)
            else:
                skipped("rppg", "rPPG", "rPPG signal data was not returned by the media probe")

        vision = None
        if decoded_frames > 0:
            vision = execute(
                "vision_keyframes", "run_vision_tool", self.run_vision_tool, video_path, probe,
                trace_reason="Decoded video frames are available for visual analysis",
            )
        else:
            reason = "No video frames were decoded"
            skipped("vision_keyframes", "run_vision_tool", reason)

        audio_quality = probe.get("audio_quality") or {}
        audio_rms = float(audio_quality.get("rms", probe.get("audio_rms", 0.0)) or 0.0)
        audio_available = bool(probe.get("audio_available"))
        audio_result = None
        if not audio_available:
            skipped("audio_asr", "run_audio_asr_tool", probe.get("audio_reason") or "No audio stream is available")
            if probe.get("audio_reason"):
                diagnostics.append(str(probe["audio_reason"]))
        elif audio_rms < 0.003:
            reason = "Audio is silent or below the minimum energy threshold"
            skipped("audio_asr", "run_audio_asr_tool", reason)
            diagnostics.append("Audio silent or very low volume")
        elif audio_quality.get("ok") is False:
            reason = f"Audio quality is not suitable for analysis ({audio_quality.get('label', 'quality check failed')})"
            skipped("audio_asr", "run_audio_asr_tool", reason)
            diagnostics.append(reason)
        else:
            audio_result = execute(
                "audio_asr", "run_audio_asr_tool", self.run_audio_asr_tool, probe, asr, asset_id,
                trace_reason=(
                    "Audio passes quality checks; speech recognition is enabled"
                    if asr
                    else "Audio passes quality checks; acoustic analysis runs with speech recognition disabled"
                ),
            )

        audio_result = audio_result if isinstance(audio_result, dict) else {}
        transcript_data = audio_result.get("transcript") or {}
        transcript = transcript_data.get("text", "") if isinstance(transcript_data, dict) else ""
        if not isinstance(transcript, str):
            transcript = ""
        if audio_available and asr and not transcript.strip():
            diagnostics.append("No speech transcript was recognized from the audio")

        text_for_emotion = str(typed_text or transcript or "").strip()
        language = "english"
        if text_for_emotion:
            try:
                from modules.text.urdu_sentiment import is_urdu_or_roman_urdu

                if is_urdu_or_roman_urdu(text_for_emotion):
                    language = "urdu_or_roman_urdu"
            except ImportError as exc:
                logger.warning("Urdu text router unavailable: %s", exc)
                diagnostics.append(f"Language routing unavailable: {exc}")

        text_result = None
        if text_for_emotion:
            text_result = execute(
                "text_nlp", "run_text_emotion_tool",
                self.run_text_emotion_tool, text_for_emotion, language,
                trace_reason=f"Text is available and routed as {language}",
            )
        else:
            skipped("text_nlp", "run_text_emotion_tool", "No typed text or recognized speech transcript")

        crisis_result = None
        if str(typed_text or "").strip() or transcript.strip():
            crisis_result = execute(
                "crisis_safety", "run_crisis_safety_tool",
                self.run_crisis_safety_tool, str(typed_text or ""), transcript,
                trace_reason="Typed text and recognized speech were both screened",
            )
        else:
            skipped("crisis_safety", "run_crisis_safety_tool", "No typed text or recognized speech to screen")

        rag_result = None
        if rag_query and rag_query.strip():
            rag_result = execute(
                "rag_support", "run_rag_tool", self.run_rag_tool, rag_query.strip(),
                trace_reason="A reference-information query was provided",
            )
        else:
            skipped("rag_support", "run_rag_tool", "No reference-information query was provided")

        return {
            "probe": probe,
            "vision": vision,
            "audio": audio_result or None,
            "transcript": transcript,
            "text": text_result,
            "crisis": crisis_result,
            "rag": rag_result,
            "language": language if text_for_emotion else None,
            "diagnostics": list(dict.fromkeys(diagnostics)),
            "agent_trace": trace,
        }
