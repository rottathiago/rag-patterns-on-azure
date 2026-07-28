"""
Tests for the ReAct loop and answer synthesis.

Testing an agent looks impossible at first: the model decides what to do, so how
do you assert anything? The answer is to stop testing the model and start
testing **the loop**. We replace the model with a script, and then everything
about the control flow becomes deterministic and assertable:

  - does a tool request actually get executed?
  - is the message protocol built correctly?
  - does the iteration cap hold?
  - is a repeated identical call detected?
  - are the tools withheld on the final turn so the model must conclude?

Those are the properties that break in production, and none of them require a
real model to verify.
"""

from __future__ import annotations

import json

import pytest

from arag import agent as agent_module
from arag.answer import ABSTAIN_MARKER, Answer, synthesize
from arag.retrieval.base import SearchResult


def _result(chunk_id: int = 1, content: str = "The overdraft fee is $35.") -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        doc_id="fee-schedule",
        heading="Fees",
        content=content,
        score=0.8,
        metadata={"title": "Fee Schedule"},
    )


def test_agent_prompt_distinguishes_scope_from_eligibility() -> None:
    assert '"within policy scope" and "qualifies" as different' in agent_module.SYSTEM_PROMPT
    assert "Say that a customer qualifies only when" in agent_module.SYSTEM_PROMPT
    assert "full eligibility cannot be confirmed" in agent_module.SYSTEM_PROMPT


# ═══════════════════════════════════════════════════════════════════════════
#  The agent loop
# ═══════════════════════════════════════════════════════════════════════════


class TestAgentLoop:
    def test_immediate_answer_makes_one_call(self, monkeypatch, scripted_llm, fake_message) -> None:
        llm = scripted_llm([fake_message(content="The fee is $35.")])
        monkeypatch.setattr(agent_module, "chat", llm)

        result = agent_module.run_agent("What is the overdraft fee?")

        assert result.answer == "The fee is $35."
        assert len(llm.calls) == 1
        assert result.tool_calls == []

    def test_executes_a_requested_tool_then_answers(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        llm = scripted_llm(
            [
                fake_message(
                    tool_calls=[fake_tool_call("call_1", "calculate", '{"expression": "35 * 3"}')]
                ),
                fake_message(content="Three fees total $105."),
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)

        result = agent_module.run_agent("Total of three overdraft fees?")

        assert result.answer == "Three fees total $105."
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "calculate"
        assert "105" in result.tool_calls[0].output

    def test_message_protocol_is_well_formed(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        """
        The function_call output item MUST precede the function_call_output item
        that answers it. Getting this wrong produces an opaque HTTP 400.
        """
        llm = scripted_llm(
            [
                fake_message(
                    tool_calls=[fake_tool_call("call_1", "calculate", '{"expression": "1+1"}')]
                ),
                fake_message(content="Two."),
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)
        agent_module.run_agent("What is one plus one?")

        second_call = llm.calls[1]["messages"]
        assert second_call[0]["role"] == "system"
        assert second_call[1]["role"] == "user"
        assert second_call[2]["type"] == "function_call"
        assert second_call[3]["type"] == "function_call_output"
        assert second_call[3]["call_id"] == "call_1"

    def test_parallel_tool_calls_in_one_turn(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        llm = scripted_llm(
            [
                fake_message(
                    tool_calls=[
                        fake_tool_call("c1", "calculate", '{"expression": "1+1"}'),
                        fake_tool_call("c2", "calculate", '{"expression": "2+2"}'),
                    ]
                ),
                fake_message(content="Done."),
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)

        result = agent_module.run_agent("Two sums")
        assert len(result.tool_calls) == 2

    def test_iteration_cap_is_enforced(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        """A model that never concludes must be stopped by us, not by the bill."""
        llm = scripted_llm(
            [
                fake_message(
                    tool_calls=[
                        fake_tool_call(f"c{i}", "calculate", json.dumps({"expression": f"{i}+1"}))
                    ]
                )
                for i in range(20)
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)

        result = agent_module.run_agent("loop forever", max_iterations=3)
        assert len(llm.calls) == 3
        assert result.hit_iteration_limit

    def test_tools_are_withheld_on_the_final_iteration(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        """Forcing a conclusion beats terminating with no answer at all."""
        llm = scripted_llm(
            [
                fake_message(
                    tool_calls=[fake_tool_call("c1", "calculate", '{"expression": "1+1"}')]
                ),
                fake_message(content="Concluded from what I have."),
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)

        agent_module.run_agent("q", max_iterations=2)

        assert llm.calls[0]["kwargs"]["tools"] is not None
        assert llm.calls[1]["kwargs"]["tools"] is None
        assert llm.calls[1]["kwargs"]["tool_choice"] == "none"

    def test_repeated_identical_call_is_short_circuited(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        """These tools are deterministic, so a repeat cannot produce new data."""
        llm = scripted_llm(
            [
                fake_message(
                    tool_calls=[fake_tool_call("c1", "calculate", '{"expression": "1+1"}')]
                ),
                fake_message(
                    tool_calls=[fake_tool_call("c2", "calculate", '{"expression": "1+1"}')]
                ),
                fake_message(content="Two."),
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)

        result = agent_module.run_agent("q", max_iterations=5)
        second = result.tool_calls[1]
        assert not second.ok
        assert "already made this exact call" in second.output

    def test_malformed_arguments_do_not_crash_the_run(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        llm = scripted_llm(
            [
                fake_message(tool_calls=[fake_tool_call("c1", "calculate", "{broken json")]),
                fake_message(content="Recovered."),
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)

        result = agent_module.run_agent("q")
        assert result.answer == "Recovered."
        assert not result.tool_calls[0].ok

    def test_hallucinated_tool_name_is_survivable(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        llm = scripted_llm(
            [
                fake_message(tool_calls=[fake_tool_call("c1", "send_email", "{}")]),
                fake_message(content="Used a real tool instead."),
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)

        result = agent_module.run_agent("q")
        assert not result.tool_calls[0].ok
        assert "no tool called" in result.tool_calls[0].output

    def test_abstention_marker_is_recognised(self, monkeypatch, scripted_llm, fake_message) -> None:
        llm = scripted_llm([fake_message(content=f"{ABSTAIN_MARKER}: nothing on crypto custody.")])
        monkeypatch.setattr(agent_module, "chat", llm)

        result = agent_module.run_agent("crypto custody policy?")
        assert result.abstained
        assert ABSTAIN_MARKER not in result.answer
        assert "crypto custody" in result.answer

    def test_trace_is_captured_for_teaching(
        self, monkeypatch, scripted_llm, fake_message, fake_tool_call
    ) -> None:
        llm = scripted_llm(
            [
                fake_message(
                    tool_calls=[fake_tool_call("c1", "calculate", '{"expression": "2*2"}')]
                ),
                fake_message(content="Four."),
            ]
        )
        monkeypatch.setattr(agent_module, "chat", llm)

        lines = agent_module.run_agent("q").trace_lines()
        assert any("calculate" in line for line in lines)
        assert any("final answer" in line for line in lines)


# ═══════════════════════════════════════════════════════════════════════════
#  Answer synthesis
# ═══════════════════════════════════════════════════════════════════════════


class TestSynthesis:
    def test_no_results_abstains_without_calling_the_model(self, monkeypatch) -> None:
        """The cheapest and most reliable hallucination guard: don't ask."""

        def explode(*args, **kwargs):
            raise AssertionError("the model must not be called with zero sources")

        monkeypatch.setattr("arag.answer.chat", explode)

        answer = synthesize("crypto custody?", [])
        assert answer.abstained
        assert answer.sources == []

    def test_sources_are_numbered_in_the_prompt(
        self, monkeypatch, scripted_llm, fake_message
    ) -> None:
        llm = scripted_llm([fake_message(content="The fee is $35 [S1].")])
        monkeypatch.setattr("arag.answer.chat", llm)

        synthesize("fee?", [_result(1), _result(2, "Second passage.")])
        prompt = llm.calls[0]["messages"][1]["content"]
        assert "[S1]" in prompt
        assert "[S2]" in prompt

    def test_unsupported_sampling_parameters_are_omitted(
        self, monkeypatch, scripted_llm, fake_message
    ) -> None:
        """GPT-5 models reject legacy temperature and top-p parameters."""
        llm = scripted_llm([fake_message(content="x [S1]")])
        monkeypatch.setattr("arag.answer.chat", llm)

        synthesize("q", [_result()])
        assert "temperature" not in llm.calls[0]["kwargs"]


class TestAnswerCitations:
    def test_extracts_cited_indices(self) -> None:
        answer = Answer(
            text="Fee is $35 [S1] and applies 3 times [S2].", sources=[_result(), _result(2)]
        )
        assert answer.cited_indices == {1, 2}
        assert len(answer.cited_sources) == 2

    def test_uncited_answer_is_flagged_as_ungrounded(self) -> None:
        assert not Answer(text="Fee is $35.", sources=[_result()]).is_grounded

    def test_abstention_counts_as_grounded(self) -> None:
        assert Answer(text="Not covered.", abstained=True).is_grounded

    def test_out_of_range_citation_is_ignored(self) -> None:
        answer = Answer(text="See [S9].", sources=[_result()])
        assert answer.cited_sources == []


class TestGuardrailPrompts:
    """The abstention and injection defences must stay in the prompts."""

    def test_system_prompts_require_abstention(self) -> None:
        from arag.answer import SYSTEM_PROMPT

        assert ABSTAIN_MARKER in SYSTEM_PROMPT
        assert ABSTAIN_MARKER in agent_module.SYSTEM_PROMPT

    def test_system_prompts_treat_retrieved_text_as_data(self) -> None:
        from arag.answer import SYSTEM_PROMPT

        assert "DATA" in SYSTEM_PROMPT
        assert "DATA" in agent_module.SYSTEM_PROMPT

    def test_agent_is_told_to_always_use_the_calculator(self) -> None:
        assert "calculate" in agent_module.SYSTEM_PROMPT
        assert "in your head" in agent_module.SYSTEM_PROMPT


class TestQuestionSet:
    def test_every_question_is_well_formed(self) -> None:
        from arag.questions import QUESTIONS

        assert len(QUESTIONS) == 6
        for question in QUESTIONS:
            assert question.text.strip()
            assert question.lesson.strip()
            assert question.ground_truth.strip()
            # Either we check for content, or we expect a refusal — never neither.
            assert question.must_contain or question.expect_abstention

    def test_ids_are_unique(self) -> None:
        from arag.questions import QUESTIONS

        ids = [q.id for q in QUESTIONS]
        assert len(ids) == len(set(ids))

    @pytest.mark.parametrize("question_id", ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"])
    def test_lookup_by_id(self, question_id: str) -> None:
        from arag.questions import get_question

        assert get_question(question_id) is not None
        assert get_question(question_id.lower()) is not None
