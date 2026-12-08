from backend.modules import chat_agent


def test_offline_replies_are_contextual_and_use_retrieved_material(monkeypatch):
    def unavailable_provider(*_args, **_kwargs):
        raise RuntimeError("hosted provider unavailable")

    monkeypatch.setattr(chat_agent, "_call_gemini", unavailable_provider)
    monkeypatch.setattr(chat_agent, "_call_groq", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(chat_agent, "_query_rag", lambda _rag, _message: (
        "[Source 1] (Study skills):\nTake one manageable study break.", True
    ))
    chat_agent._response_cache.clear()

    counsellor_reply = chat_agent._run_turn(
        "student-1", "Connect me with a counsellor", rag_pipeline=object()
    )
    exam_reply = chat_agent._run_turn(
        "student-2", "I'm stressed about upcoming exams", rag_pipeline=object()
    )
    gaming_reply = chat_agent._run_turn(
        "student-3", "Tilted after late-night gaming and can't sleep", rag_pipeline=object()
    )
    roman_urdu_reply = chat_agent._run_turn(
        "student-urdu", "Mujhe exams ki tension hai", rag_pipeline=object()
    )

    assert counsellor_reply["provider"] == "offline-local-rag"
    assert "booking options" in counsellor_reply["reply"]
    assert "20 minutes" in exam_reply["reply"]
    assert "screen-free wind-down" in gaming_reply["reply"]
    assert "Aane wale exams" in roman_urdu_reply["reply"]
    assert "[Source 1]" in exam_reply["reply"]
    assert len({counsellor_reply["reply"], exam_reply["reply"], gaming_reply["reply"]}) == 3


def test_offline_reply_stays_specific_when_no_corpus_matches(monkeypatch):
    def unavailable_provider(*_args, **_kwargs):
        raise RuntimeError("hosted provider unavailable")

    monkeypatch.setattr(chat_agent, "_call_gemini", unavailable_provider)
    monkeypatch.setattr(chat_agent, "_call_groq", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(chat_agent, "_query_rag", lambda _rag, _message: ("", False))
    chat_agent._response_cache.clear()

    result = chat_agent._run_turn(
        "student-no-corpus", "I'm stressed out about upcoming exams", rag_pipeline=None
    )

    assert result["provider"] == "offline-local"
    assert "20 minutes" in result["reply"]


def test_recent_turns_and_actual_message_reach_hosted_pipeline(monkeypatch):
    captured = {}
    chat_agent._response_cache.clear()
    chat_agent._set_session_history(
        "student-history",
        [
            {"role": "user", "content": "I have been worrying about exams."},
            {"role": "assistant", "content": "Which part feels most urgent?"},
        ],
    )
    monkeypatch.setattr(chat_agent, "_query_rag", lambda _rag, _message: ("", False))

    def hosted_reply(_session_id, prompt):
        captured["prompt"] = prompt
        return "Let's take one step at a time."

    monkeypatch.setattr(chat_agent, "_call_gemini", hosted_reply)

    result = chat_agent._run_turn(
        "student-history", "I cannot focus on my next paper", rag_pipeline=None
    )

    assert result["provider"] == "gemini"
    assert "I have been worrying about exams." in captured["prompt"]
    assert "Which part feels most urgent?" in captured["prompt"]
    assert "I cannot focus on my next paper" in captured["prompt"]
