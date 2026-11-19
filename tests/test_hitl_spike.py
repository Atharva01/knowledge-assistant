"""The pause-and-resume spike (docs/designs/hitl-design.md, "Spike tests"). Each test is a placeholder until the spike is run:
it names one thing the spike must show before `ask_user` is built. They are skipped so the suite stays green."""
import pytest

PENDING = pytest.mark.skip(reason="spike: not run yet")


@PENDING
def test_pause_then_restart_then_resume_gives_the_right_answer():
    ...


@PENDING
def test_reject_and_edit_decisions_behave_as_documented():
    ...


@PENDING
def test_a_second_resume_of_the_same_pause_is_refused():
    ...


@PENDING
def test_another_user_cannot_resume_the_thread_404():
    ...


@PENDING
def test_the_answer_survives_a_summary_on_a_long_thread():
    """Answer ask_user, push the thread past AGENT_SUMMARIZE_TOKENS, ask a follow-up: the answer is still used."""


@PENDING
def test_a_pause_in_the_same_turn_as_a_summary_keeps_the_pending_tool_call():
    ...


@PENDING
def test_an_expired_pause_says_so_and_the_thread_accepts_a_new_message():
    ...


@PENDING
def test_one_question_and_one_resume_spend_one_chat_quota():
    ...


@PENDING
def test_the_run_record_shows_paused_then_ok():
    ...
