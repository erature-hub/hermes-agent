"""Regression for #t_25b6f181 — a delivered machinery notification is not a user message.

The compaction summary is the one place the model learns *what the user asked*: it quotes the compacted
region's real user rows verbatim under a header promising "the user's actual words ... override any
paraphrase", and it restates the newest real ask in a deterministic ``## Historical Task Snapshot`` the
summarizer cannot argue with. Both used to classify a user-role row by the *shape of its body*, so a
kanban wake — delivered as ``role="user"`` with ``display_kind="internal_notification"`` and reading
``[kanban] Task <id> crashed (worker exited); dispatcher will retry.`` — was quoted as the user's own
words and anchored as the task. A notice about a card that finished 40 hours earlier then came back on
every later turn with the authority of a typed instruction, and ``_reappend_inflight_user_task``
re-issued it as the transcript's newest user row.

Identity decides, not content: the row's ``display_kind`` is what the delivery path recorded about
*where the row came from*, so a notification whose body happens to read like a request cannot pass as a
human turn. Rows written before the kind survived a compaction carry no kind, so the wake's own shape
stays as the fallback for them.
"""

from __future__ import annotations

import pytest

from agent.context_compressor import ContextCompressor, _build_verbatim_user_section
from agent.conversation_compression import _is_real_user_message
from agent.conversation_compression_scaffolding import is_machinery_user_row, is_user_role_scaffolding
# Loaded at module scope: the compression predicates import it lazily from inside the call, and a lazy
# import during a test would run the checkout's boot path under the home-I/O guard.
import agent.conversation_loop

NOTICE = (
    "[kanban] Task t_6e5efeb1 crashed (worker exited); dispatcher will retry.\n"
    "Title: [CI-GUARD] a test that patches a removed module attribute should fail with the "
    "migration hint, not a bare AttributeError"
)
ASK = "please fix the compaction carry path"


def _delivered(content: str = NOTICE, kind: str = "internal_notification") -> dict:
    """A user-role row exactly as the gateway's machinery delivery persists it."""
    return {"role": "user", "content": content, "display_kind": kind}


def _laundered(content: str = NOTICE) -> dict:
    """The same notice as a pre-fix compaction left it: kind dropped, body intact."""
    return {"role": "user", "content": content}


class TestMachineryIdentity:
    @pytest.mark.parametrize("kind", ["internal_notification", "process_complete", "async_delegation_complete"])
    def test_every_machinery_kind_is_not_a_human_row(self, kind: str) -> None:
        row = _delivered(kind=kind)
        assert is_machinery_user_row(row) is True
        assert is_user_role_scaffolding(row) is True

    def test_a_steer_row_is_still_human_input(self) -> None:
        """/steer is typed for the renderer and the alternation repair, but it IS the person speaking."""
        assert is_machinery_user_row({"role": "user", "content": "stop, do X", "display_kind": "steer"}) is False

    def test_a_plain_user_row_is_human_input(self) -> None:
        assert is_machinery_user_row({"role": "user", "content": ASK}) is False
        assert is_user_role_scaffolding({"role": "user", "content": ASK}) is False

    def test_a_machinery_kind_on_a_non_user_row_is_not_a_user_row(self) -> None:
        """The predicate answers about user-role rows only; assistant carriers keep their own kinds."""
        assert is_machinery_user_row({"role": "assistant", "content": "x", "display_kind": "hidden"}) is False

    @pytest.mark.parametrize("kind", ["internal_notification", "process_complete", "async_delegation_complete"])
    def test_the_compression_real_user_predicate_rejects_a_delivered_notice(self, kind: str) -> None:
        """The one predicate every compaction/anchor decision shares must see the delivery as machinery."""
        assert _is_real_user_message(_delivered(kind=kind)) is False

    def test_the_compression_real_user_predicate_still_accepts_a_person(self) -> None:
        assert _is_real_user_message({"role": "user", "content": ASK}) is True


class TestVerbatimUserSection:
    def test_a_delivered_notification_is_not_quoted_as_the_users_words(self) -> None:
        section = _build_verbatim_user_section([{"role": "user", "content": ASK}, _delivered()])
        assert ASK in section
        assert "crashed (worker exited)" not in section

    def test_a_laundered_notification_is_not_quoted_either(self) -> None:
        """A row whose kind an older compaction dropped is caught by the wake's own shape."""
        section = _build_verbatim_user_section([{"role": "user", "content": ASK}, _laundered()])
        assert ASK in section
        assert "crashed (worker exited)" not in section

    def test_a_machinery_only_region_has_no_user_section(self) -> None:
        assert _build_verbatim_user_section([_delivered()]) == ""


class TestHistoricalTaskSnapshot:
    def test_the_snapshot_anchors_on_the_human_ask_not_the_notice(self) -> None:
        snapshot = ContextCompressor._latest_user_task_snapshot(
            [{"role": "user", "content": ASK}, {"role": "assistant", "content": "on it"}, _delivered()]
        )
        assert snapshot is not None
        assert ASK in snapshot
        assert "crashed (worker exited)" not in snapshot

    def test_a_machinery_only_region_anchors_on_nothing(self) -> None:
        assert ContextCompressor._latest_user_task_snapshot([_delivered()]) is None

    def test_a_laundered_notice_never_becomes_the_task(self) -> None:
        snapshot = ContextCompressor._latest_user_task_snapshot([{"role": "user", "content": ASK}, _laundered()])
        assert snapshot is not None and "crashed" not in snapshot
        assert ContextCompressor._latest_user_task_snapshot([_laundered()]) is None


class TestInflightReplay:
    """``_reappend_inflight_user_task`` restates the in-flight ask as the newest user row."""

    @pytest.mark.parametrize("row_factory", [_delivered, _laundered], ids=["stamped-kind", "laundered"])
    def test_a_notice_is_never_the_in_flight_task(self, row_factory) -> None:
        messages = [row_factory(), {"role": "assistant", "content": ""}]
        assert ContextCompressor._find_inflight_user_task(messages) is None

    def test_a_real_unanswered_ask_is_still_the_in_flight_task(self) -> None:
        """Control: the guard must not stop a genuinely unanswered human turn being restated."""
        ask = {"role": "user", "content": ASK}
        found = ContextCompressor._find_inflight_user_task([ask, _delivered(), {"role": "assistant", "content": ""}])
        assert found is ask

    def test_a_finished_ask_is_not_replayed(self) -> None:
        """Control: a delivered answer means the ask was answered, machinery notice or not."""
        messages = [
            {"role": "user", "content": ASK},
            _delivered(),
            {"role": "assistant", "content": "fixed in the carry path"},
        ]
        assert ContextCompressor._find_inflight_user_task(messages) is None
