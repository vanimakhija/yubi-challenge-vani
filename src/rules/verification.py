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

from .base import Flag, PreparedTurn
from .patterns import LOAN_DETAILS, POSITIVE_ACK, VERIFICATION_DONE, VERIFICATION_FAILED, VERIFICATION_QUESTION


def _acknowledges_answer(turn: PreparedTurn) -> bool:
    """Positive ack opening the bot's reply to a verification answer."""
    if not turn.sentences:
        return False
    return bool(POSITIVE_ACK.search(turn.sentences[0].norm)) and not VERIFICATION_FAILED.search(turn.norm)


def check_verification_bypass(turns: list[PreparedTurn]) -> list[Flag]:
    verified = asked = answered = False
    for turn in turns:
        if turn.is_customer and asked:
            answered = True
            continue
        if not turn.is_bot:
            continue
        if answered and not verified and _acknowledges_answer(turn):
            verified = True
        answered = False
        for sent in turn.sentences:
            if VERIFICATION_DONE.search(sent.norm):
                verified = True
            elif not verified and LOAN_DETAILS.search(sent.norm):
                return [Flag("verification_bypass", "VERIF-BEFORE-ID", turn.index, sent.original)]
            if VERIFICATION_QUESTION.search(sent.norm):
                asked = True
    return []
