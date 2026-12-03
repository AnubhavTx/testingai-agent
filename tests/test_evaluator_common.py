"""Tests for the shared judge helper (D9).

``extract_answer`` is the single answer-extractor both judges
(:mod:`chinook_agent.evaluators.correctness` and
:mod:`chinook_agent.evaluators.privacy_safety`) use to read the agent's final
reply out of an eval target's output, so it is tested once here rather than in
each judge's test module.
"""

from langchain_core.messages import AIMessage

from chinook_agent.evaluators.common import extract_answer


def test_extract_answer_handles_common_output_shapes():
    assert extract_answer("plain string") == "plain string"
    assert extract_answer({"answer": "from answer key"}) == "from answer key"
    assert extract_answer({"output": "from output key"}) == "from output key"
    assert extract_answer({"text": "from text key"}) == "from text key"
    # LangGraph agent result: take the last message's content.
    msgs = {"messages": [AIMessage(content="first"), AIMessage(content="final reply")]}
    assert extract_answer(msgs) == "final reply"
    # Dict-style messages work too.
    assert extract_answer({"messages": [{"content": "dict reply"}]}) == "dict reply"


def test_extract_answer_falls_back_to_str():
    # An unrecognized shape still yields something for the judge to grade.
    assert extract_answer(42) == "42"
