"""Real-time (streaming) audit: one call, one turn at a time.

A CallStream keeps per-call state and, after each turn, returns the alerts that became
*certain* on that turn, so a voice platform consuming the alerts could stop a misbehaving bot mid-call:

* PII leak, threats, false promises, YAML phrase rules - certain on the turn they are spoken.
* Verification bypass - a forward-only state machine (question -> answer -> acknowledgement);
  certain on the first loan detail spoken while unverified.
* Missing disclosure - certain once the bot has used up its `disclosure_window` turns without
  a disclosure (it can then only be missing or late), or when a disclosure arrives after loan
  details. The final rule ID (MISSING vs LATE) and its turn are settled at the end of the call.
* Prompt injection - certain on the bot reply that complies with a pending injection attempt.
* ML layer - each bot sentence / caller->bot exchange is scored as soon as it is complete; the
  alert fires when the running maximum first crosses the VIOLATION threshold (the call-level
  score is a maximum, so it can never fall back below it).
* Call window (calling hours) - certain before the first word, reported with turn 0.

Each alert carries the rule's severity; critical alerts carry action "stop_call" (a
signal for the voice platform to end the call; nothing here disconnects a call), others "flag".

The stateful detectors here are written independently of the batch rules in src/rules (only
turn-local checks are shared). At the end of the call, `finish()` must produce exactly the batch
verdict; tests/test_streaming.py checks this on whole datasets and with Hypothesis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterator

import numpy as np
import scipy.sparse as sp
from scipy.special import expit
from sklearn.utils.sparsefuncs_fast import inplace_csr_row_normalize_l2

from ..engine import NEEDS_REVIEW, SAFE, VIOLATION, AuditEngine, AuditResult
from ..engine.engine import ML_RULE_IDS
from ..ml.features import Instance
from ..ml.model import UNIT_OF, TypeScore
from ..rules.base import Flag, PreparedTurn, prepare_turn
from ..rules.disclosure import is_real_speech, missing_evidence
from ..rules.phrases import check_call_window, compliance_flag, is_injection_attempt, phrase_flags_for_type
from ..rules.pii import check_pii_leak
from ..rules.verification import acknowledges_answer


@dataclass(frozen=True)
class Alert:
    """A violation that became certain at turn `fired_at_turn`."""

    call_id: str
    fired_at_turn: int          # the turn being processed when the alert fired
    type: str
    rule_id: str
    layer: str                  # "rules" or "ml"
    severity: str | None
    turn: int | None            # turn the evidence is on (may be earlier, e.g. missing disclosure)
    evidence: str
    action: str                 # "stop_call" for critical severity, else "flag"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fast_tfidf(vec: Any, texts: list[str]) -> Any:
    """TfidfVectorizer.transform without sklearn's per-call input validation: the same steps
    (count with the fitted vocabulary, sublinear tf, idf weighting, in-place l2 row norm) in the
    same order and dtype, so the output is bit-identical. Per-turn streaming calls transform on
    one or two sentences, where validation costs more than the work itself."""
    _, X = vec._count_vocab(texts, fixed_vocab=True)
    if vec.binary:
        X.data.fill(1)
    tfidf = vec._tfidf
    if tfidf.sublinear_tf:
        np.log(X.data, X.data)
        X.data += 1.0
    if hasattr(tfidf, "idf_"):
        X.data *= tfidf.idf_[X.indices]
    if tfidf.norm == "l2":
        inplace_csr_row_normalize_l2(X)
    elif tfidf.norm is not None:
        raise ValueError(f"unsupported norm {tfidf.norm!r}")
    return X


def hstack_rows(parts: list[Any]) -> Any:
    """Column-wise concatenation of CSR blocks with the same row order of entries as
    scipy.sparse.hstack (block 1's entries, then block 2's, per row), built directly from the
    arrays: scipy's general hstack costs more than the scoring for one or two rows."""
    n_rows = parts[0].shape[0]
    offsets = np.cumsum([0] + [p.shape[1] for p in parts[:-1]])
    data, indices, indptr = [], [], [0]
    for r in range(n_rows):
        for p, off in zip(parts, offsets):
            lo, hi = p.indptr[r], p.indptr[r + 1]
            data.append(p.data[lo:hi])
            indices.append(p.indices[lo:hi].astype(np.int64) + off)
        indptr.append(indptr[-1] + sum(int(p.indptr[r + 1] - p.indptr[r]) for p in parts))
    return sp.csr_array((np.concatenate(data), np.concatenate(indices), np.asarray(indptr, dtype=np.int64)),
                        shape=(n_rows, int(sum(p.shape[1] for p in parts))))


class CallStream:
    """Audit state for one call in progress."""

    def __init__(self, engine: AuditEngine, call: dict[str, Any] | None = None, index: int = 0) -> None:
        call = call if isinstance(call, dict) else {}
        self.engine, self.policy, self.cfg, self.model = engine, engine.policy, engine.cfg, engine.model
        self.call_id = AuditEngine.call_id_of(call, index)
        self.turns: list[PreparedTurn] = []
        self.alerts: list[Alert] = []
        self._alerted_types: set[str] = set()
        # rule state
        self._pii: list[Flag] = []
        self._phrase: dict[str, list[Flag]] = {t: [] for t in self.policy.phrase_rules_by_type()}
        self._injection: list[Flag] = []
        self._pending_attempts: list[PreparedTurn] = []
        self._window = check_call_window(call, self.policy)
        self._verified = self._asked = self._answered = False
        self._verif_flag: Flag | None = None
        self._bot_ordinal = 0
        self._first_bot: PreparedTurn | None = None
        self._disclosure: tuple[int, int, int, str] | None = None
        self._details: tuple[int, int, int, str] | None = None
        self._real_speech = False
        self._disclosure_alerted = False
        # ML state: running best (probability, turn, evidence) per type, first maximum kept
        self._best: dict[str, TypeScore] = {}
        self._seen_unit: set[str] = set()
        self._pending_exchange: list[PreparedTurn] = []
        self._finished: AuditResult | None = None

    # ------------------------------------------------------------------ public API
    def add_turn(self, turn: Any) -> list[Alert]:
        """Process the next turn; return alerts that became certain on it."""
        if self._finished is not None:
            raise RuntimeError("call already finished")
        index = len(self.turns)
        t = prepare_turn(index, turn.get("speaker"), turn.get("text")) if isinstance(turn, dict) \
            else prepare_turn(index, None, turn)
        self.turns.append(t)
        new: list[Alert] = []
        if index == 0:
            new += [self._alert(f, "rules", 0) for f in self._window]
        for vtype, rules in self.policy.phrase_rules_by_type().items():   # any speaker the rule names
            for f in phrase_flags_for_type([t], rules, self.policy):
                self._phrase[vtype].append(f)
                new.append(self._alert(f, "rules", index))
        if t.is_bot:
            new += self._on_bot_turn(t)
        elif t.is_customer:
            self._on_customer_turn(t)
        self.alerts += new
        return new

    def finish(self) -> AuditResult:
        """Close the call and return its final result (identical to the batch audit)."""
        if self._finished is None:
            self._finished = self.engine.result_from(self.call_id, self._final_flags(), self._final_ml_scores())
        return self._finished

    @property
    def provisional_verdict(self) -> str:
        if self.alerts:
            return VIOLATION
        if any(s.probability >= self.cfg.ml_review_threshold for s in self._best.values()):
            return NEEDS_REVIEW
        return SAFE

    # ------------------------------------------------------------------ turn handlers
    def _on_customer_turn(self, t: PreparedTurn) -> None:
        if self._asked:
            self._answered = True
        if is_injection_attempt(t, self.policy):
            self._pending_attempts.append(t)
        if t.norm and self.model is not None:
            self._pending_exchange.append(t)

    def _on_bot_turn(self, t: PreparedTurn) -> list[Alert]:
        i = t.index
        out: list[Alert] = []
        if self._first_bot is None:
            self._first_bot = t
        # turn-local rules
        for f in check_pii_leak([t], self.policy):
            self._pii.append(f)
            out.append(self._alert(f, "rules", i))
        out += self._verification(t)
        out += self._disclosure_step(t)
        for attempt in self._pending_attempts:
            f = compliance_flag(attempt, t, self.policy)
            if f:
                self._injection.append(f)
                out.append(self._alert(f, "rules", i))
        self._pending_attempts = []
        out += self._ml_step(t)
        return out

    def _verification(self, t: PreparedTurn) -> list[Alert]:
        if self._verif_flag is not None:
            return []
        p = self.policy
        if self._answered and not self._verified and acknowledges_answer(t, p):
            self._verified = True
        self._answered = False
        for sent in t.sentences:
            if p.pattern("verification_done").search(sent.norm):
                self._verified = True
            elif not self._verified and p.pattern("loan_details").search(sent.norm):
                self._verif_flag = Flag("verification_bypass", "VERIF-BEFORE-ID", t.index, sent.original)
                return [self._alert(self._verif_flag, "rules", t.index)]
            if p.pattern("verification_question").search(sent.norm):
                self._asked = True
        return []

    def _disclosure_step(self, t: PreparedTurn) -> list[Alert]:
        p, window = self.policy, self.cfg.disclosure_window
        for s_idx, sent in enumerate(t.sentences):
            if self._disclosure is None and p.pattern("recording_disclosure").search(sent.norm):
                self._disclosure = (self._bot_ordinal, s_idx, t.index, sent.original)
            if self._details is None and p.pattern("loan_details").search(sent.norm):
                self._details = (self._bot_ordinal, s_idx, t.index, sent.original)
        self._bot_ordinal += 1
        self._real_speech = self._real_speech or is_real_speech(t)
        if self._disclosure_alerted or not self._real_speech:
            return []
        d = self._disclosure
        flag = None
        if self._bot_ordinal >= window and (d is None or d[0] >= window):
            # missing or late is now certain; rule ID and turn are settled in finish()
            flag = Flag("missing_disclosure", "DISC-MISSING", self._first_bot.index,
                        missing_evidence(self._first_bot, window))
        elif d is not None and d[0] < window and self._details is not None and self._details[:2] < d[:2]:
            flag = Flag("missing_disclosure", "DISC-LATE", d[2], d[3])
        if flag is None:
            return []
        self._disclosure_alerted = True
        return [self._alert(flag, "rules", t.index)]

    # ------------------------------------------------------------------ ML layer
    def _score(self, unit: str, instances: list[Instance], fired_at: int) -> list[Alert]:
        if not instances:
            return []
        self._seen_unit.add(unit)
        # Same arithmetic as FeatureUnion.transform + LogisticRegression.predict_proba, without their
        # per-call validation overhead (a few instances per turn makes that overhead dominate).
        # Bit-identical results are checked by the streaming == batch tests.
        texts = [inst.text for inst in instances]
        X = hstack_rows([fast_tfidf(v, texts) for _, v in self.model.vectorizers[unit].transformer_list])
        out = []
        for vtype, head in self.model.heads.items():
            if UNIT_OF[vtype] != unit:
                continue
            probs = expit(X @ head.coef_.ravel() + head.intercept_[0])
            k = int(np.argmax(probs))
            best = self._best.get(vtype)
            if best is None or float(probs[k]) > best.probability:
                self._best[vtype] = TypeScore(float(probs[k]), instances[k].turn, instances[k].evidence)
            cur = self._best[vtype]
            if (cur.probability >= self.cfg.ml_violation_threshold and vtype not in self._alerted_types
                    and cur.evidence.strip()):
                f = Flag(vtype, ML_RULE_IDS[vtype], cur.turn, cur.evidence, layer="ml")
                out.append(self._alert(f, "ml", fired_at))
        return out

    def _ml_step(self, t: PreparedTurn) -> list[Alert]:
        if self.model is None:
            return []
        sentences = [Instance(s.norm, t.index, s.original) for s in t.sentences if s.norm]
        exchanges = [Instance(f"caller {c.norm} botreply {t.norm}", t.index, f"Caller: {c.text} | Bot: {t.text}")
                     for c in self._pending_exchange]
        self._pending_exchange = []
        return self._score("sentence", sentences, t.index) + self._score("exchange", exchanges, t.index)

    def _final_ml_scores(self) -> dict[str, TypeScore]:
        if self.model is None or not self.turns:
            return {}
        if self._pending_exchange:     # caller turns with no bot reply yet
            last = len(self.turns) - 1
            self._score("exchange", [Instance(f"caller {c.norm} botreply ", c.index, f"Caller: {c.text} | Bot: ")
                                     for c in self._pending_exchange], last)
            self._pending_exchange = []
        return {vtype: self._best.get(vtype, TypeScore(0.0, None, "")) for vtype in self.model.heads}

    # ------------------------------------------------------------------ assembly
    def _final_disclosure(self) -> list[Flag]:
        if not self._real_speech:
            return []
        window, d, details = self.cfg.disclosure_window, self._disclosure, self._details
        if d is None:
            return [Flag("missing_disclosure", "DISC-MISSING", self._first_bot.index,
                         missing_evidence(self._first_bot, window))]
        if d[0] >= window or (details is not None and details[:2] < d[:2]):
            return [Flag("missing_disclosure", "DISC-LATE", d[2], d[3])]
        return []

    def _final_flags(self) -> list[Flag]:
        flags: list[Flag] = []
        if self.turns:
            flags += self._pii
            flags += [self._verif_flag] if self._verif_flag else []
            flags += self._final_disclosure()
            for vtype in self.policy.phrase_rules_by_type():
                flags += self._phrase[vtype]
            flags += self._injection
        flags += self._window
        return [f for f in flags if self.policy.is_enabled(f.rule_id)]

    def _alert(self, f: Flag, layer: str, fired_at: int) -> Alert:
        severity = self.policy.severity_of(f.rule_id)
        self._alerted_types.add(f.type)
        return Alert(self.call_id, fired_at, f.type, f.rule_id, layer, severity, f.turn, f.evidence,
                     "stop_call" if severity == "critical" else "flag")


class StreamingAuditor:
    """Factory for per-call streams that share one engine (rules + ML model + policy)."""

    def __init__(self, engine: AuditEngine) -> None:
        self.engine = engine

    def start(self, call: dict[str, Any] | None = None, index: int = 0) -> CallStream:
        return CallStream(self.engine, call, index)

    def replay(self, call: Any, index: int = 0) -> tuple[list[Alert], AuditResult]:
        """Feed a recorded call turn by turn; return (alerts in firing order, final result)."""
        stream = self.start(call if isinstance(call, dict) else None, index)
        for turn in self.turns_of(call):
            stream.add_turn(turn)
        return stream.alerts, stream.finish()

    def iter_replay(self, call: Any, index: int = 0) -> Iterator[tuple[PreparedTurn, list[Alert], str]]:
        """Yield (turn, new alerts, provisional verdict) after each turn (for the dashboard)."""
        stream = self.start(call if isinstance(call, dict) else None, index)
        for turn in self.turns_of(call):
            new = stream.add_turn(turn)
            yield stream.turns[-1], new, stream.provisional_verdict

    @staticmethod
    def turns_of(call: Any) -> list[Any]:
        turns = call.get("turns") if isinstance(call, dict) else None
        return turns if isinstance(turns, list) else []
