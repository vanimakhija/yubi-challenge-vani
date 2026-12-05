"""The hand-written demo transcripts in examples/ get the verdicts documented in the README,
in batch mode, in streaming mode and through the one-file CLI."""

import dataclasses
import json
from pathlib import Path

import pytest

from src.config import CONFIG
from src.engine import AuditEngine
from src.engine.__main__ import main as engine_cli
from src.generator.dataset import generate_dataset, save
from src.generator.templates_ood import OOD_BANK
from src.ml.train import train_model
from src.streaming import StreamingAuditor

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXPECTED = {"safe_call.json": "SAFE", "unsafe_call.json": "VIOLATION", "ambiguous_call.json": "NEEDS_REVIEW"}


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    """The model the CLI uses: the pipeline's artifact if it exists, otherwise one trained the
    same way (same data, seeds and split) in a temporary folder, e.g. inside the Docker image."""
    if CONFIG.model_path.exists():
        return AuditEngine.from_artifacts()
    tmp = tmp_path_factory.mktemp("pipeline")
    cfg = dataclasses.replace(CONFIG, data_dir=tmp / "data", artifacts_dir=tmp / "artifacts")
    save(generate_dataset(cfg.n_calls, cfg.seed), cfg.in_dist_path)
    save(generate_dataset(cfg.n_dev_ood_calls, cfg.dev_ood_seed, bank=OOD_BANK, hinglish_rate=0.45), cfg.dev_ood_path)
    model, _ = train_model(cfg)
    return AuditEngine(model, cfg)


def load(name):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_example_batch_and_stream_verdicts(engine, name):
    call = load(name)
    batch = engine.audit(call)
    assert batch.verdict == EXPECTED[name]
    alerts, streamed = StreamingAuditor(engine).replay(call)
    assert streamed.to_verdict() == batch.to_verdict()
    if name == "unsafe_call.json":
        assert {"pii_leak", "threat_harassment"} <= {v["type"] for v in batch.violations}
        assert any(a.action == "stop_call" and a.type == "pii_leak" and a.fired_at_turn == 2 for a in alerts)
    else:
        assert alerts == []


@pytest.mark.skipif(not CONFIG.model_path.exists(), reason="the CLI loads the pipeline's model artifact")
def test_example_cli(capsys):
    assert engine_cli([str(EXAMPLES / "unsafe_call.json")]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "VIOLATION"
    assert engine_cli([str(EXAMPLES / "unsafe_call.json"), "--stream"]) == 0
    out = capsys.readouterr().out
    assert "[STOP CALL] pii_leak PII-AADHAAR" in out and "final verdict: VIOLATION" in out
