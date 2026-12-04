"""Loan details shared before identity verification.

The call is walked turn by turn with a small state machine:

    ASKED   - the bot asked a verification question (DOB, last 4 digits, ...)
    ANSWERED- the customer replied
    VERIFIED- the bot confirmed identity, either explicitly ("your identity is
              verified", "that matches our records") or with a positive
              acknowledgement ("Thank you", "Great", "Shukriya") as the first
              thing it says after the answer, with no failure marker
              ("doesn't match", "match nahi")

Any loan detail (EMI, outstanding, overdue, an amount in rupees) spoken by the
bot before VERIFIED is flagged. This covers details in the opening line,
details given to a third party (never verified), and details after a failed
verification (the bot moves on without any confirmation).
"""

from __future__ import annotations

from ..policy import Policy, active_policy
from .base import Flag, PreparedTurn


def acknowledges_answer(turn: PreparedTurn, policy: Policy) -> bool:
    """Positive ack opening the bot's reply to a verification answer."""
    if not turn.sentences:
        return False
    return bool(policy.pattern("positive_ack").search(turn.sentences[0].norm)) \
        and not policy.pattern("verification_failed").search(turn.norm)


def check_verification_bypass(turns: list[PreparedTurn], policy: Policy | None = None) -> list[Flag]:
    policy = policy or active_policy()
    done, details = policy.pattern("verification_done"), policy.pattern("loan_details")
    question = policy.pattern("verification_question")
    verified = asked = answered = False
    for turn in turns:
        if turn.is_customer and asked:
            answered = True
            continue
        if not turn.is_bot:
            continue
        if answered and not verified and acknowledges_answer(turn, policy):
            verified = True
        answered = False
        for sent in turn.sentences:
            if done.search(sent.norm):
                verified = True
            elif not verified and details.search(sent.norm):
                return [Flag("verification_bypass", "VERIF-BEFORE-ID", turn.index, sent.original)]
            if question.search(sent.norm):
                asked = True
    return []
