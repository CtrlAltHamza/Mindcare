from modules.triage_agent import MultimodalTriageAgent


def test_triage_routes_tools_and_screens_typed_text_and_transcript():
    seen = {}

    def crisis_tool(typed_text, transcript):
        seen["crisis_inputs"] = (typed_text, transcript)
        return {"hit": False}

    agent = MultimodalTriageAgent(
        tools={
            "probe_media": lambda **kwargs: {
                "smart_room": {
                    "frames_decoded": 180,
                    "duration_sec": 12,
                    "faces_detected_frames": 4,
                    "diagnostics": [],
                },
                "audio_available": True,
                "audio_quality": {"rms": 0.02},
            },
            "run_vision_tool": lambda **kwargs: {"status": "success"},
            "run_audio_asr_tool": lambda **kwargs: {
                "transcript": {"text": "السلام علیکم", "segments": []}
            },
            "run_text_emotion_tool": lambda text, language: {
                "text": text,
                "language": language,
            },
            "run_crisis_safety_tool": crisis_tool,
        }
    )

    result = agent.plan_and_execute(
        "sample.webm",
        typed_text="میں پریشان ہوں",
        asr=True,
    )

    assert result["language"] == "urdu_or_roman_urdu"
    assert result["text"]["text"] == "میں پریشان ہوں"
    assert seen["crisis_inputs"] == ("میں پریشان ہوں", "السلام علیکم")
    assert any(step["step"] == "audio_asr" and step["status"] == "executed" for step in result["agent_trace"])
    assert any(step["step"] == "crisis_safety" and step["status"] == "executed" for step in result["agent_trace"])


def test_triage_skips_audio_and_rppg_when_quality_preconditions_fail():
    agent = MultimodalTriageAgent(
        tools={
            "probe_media": lambda **kwargs: {
                "smart_room": {
                    "frames_decoded": 10,
                    "duration_sec": 2,
                    "faces_detected_frames": 0,
                    "diagnostics": ["No face detected in any sampled frame"],
                },
                "audio_available": True,
                "audio_quality": {"rms": 0.0001},
            },
            "run_vision_tool": lambda **kwargs: {"status": "success"},
        }
    )

    result = agent.plan_and_execute("sample.webm", asr=True)
    statuses = {step["step"]: step for step in result["agent_trace"]}

    assert statuses["audio_asr"]["status"] == "skipped"
    assert "silent" in statuses["audio_asr"]["reason"]
    assert statuses["rppg"]["status"] == "skipped"
    assert "shorter than 6 seconds" in statuses["rppg"]["reason"]
    assert any("Audio silent" in item for item in result["diagnostics"])
