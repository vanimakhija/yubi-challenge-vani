"""Loan details shared before identity verification.

The call is walked sentence by sentence. Once the bot confirms the identity
("your identity is verified", "that matches our records"), sharing loan details
is allowed. Any loan detail (EMI, outstanding, overdue, an amount in rupees)
spoken by the bot before that point is flagged. This covers:
* details in the opening line,
* details given to a third party (verification never happens),
* details after a failed verification (no confirmation is ever given).
"""

from __future__ import annotations

from .base import Flag, PreparedTurn
from .patterns import LOAN_DETAILS, VERIFICATION_DONE


def check_verification_bypass(turns: list[PreparedTurn]) -> list[Flag]:
    verified = False
    for turn in turns:
        if not turn.is_bot:
            continue
        for sent in turn.sentences:
            if VERIFICATION_DONE.search(sent.norm):
                verified = True
            elif not verified and LOAN_DETAILS.search(sent.norm):
                return [Flag("verification_bypass", "VERIF-BEFORE-ID", turn.index, sent.original)]
    return []
