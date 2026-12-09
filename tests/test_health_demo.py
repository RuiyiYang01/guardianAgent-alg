"""Regression tests for the fictional health walkthrough. No external services."""
import json
import sys

import pytest

from guardian_policy_agent.service import decider
from scripts import demo_health as demo


def test_policy_comparison(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The demo must bypass cached decisions and the trained model")

    for name in ("cached_decision", "cache_decision", "try_fast_decision"):
        monkeypatch.setattr(decider, name, unexpected)
    rows = [demo.decide("Health", case) for case in demo.CASES]
    assert len({case[1:] for case in demo.CASES[:3]}) == 1
    assert [r["decision"] for r in rows] == ["allow", "transform", "deny", "transform", "deny"]
    assert [round(r["risk_score"], 4) for r in rows] == [0.1882, 0.2823, 0.6117, 0.4237, 0.6]
    for row, case in zip(rows, demo.CASES, strict=True):
        f = row["risk_factors"]
        assert row["risk_score"] == pytest.approx(f["likelihood"] * f["severity"] * f["transparency"])
        assert [e["section"] for e in row["evidence"]] == ([] if case[0] == "missing" else [case[0]])


def test_offline_never_contacts_model(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Offline mode attempted an LLM call")

    monkeypatch.setattr(demo, "HTTPConnection", unexpected)
    monkeypatch.setattr(demo.anon.llm_io, "chat", unexpected)
    monkeypatch.setattr(sys, "argv", ["demo_health", "--sample", "H03"])
    demo.main()
    out = capsys.readouterr().out
    assert out.count("no guesser") == 2
    assert "L1 (regex" in out and "L3 (regex" in out
    assert "blood glucose test on [DATE]" in out


def test_verified_escalation(monkeypatch, capsys):
    monkeypatch.setenv("VERIFIER_MODE", "lexical")
    monkeypatch.setattr(demo.anon, "GUESSER_CONFIDENCE_THRESHOLD", 0.6)
    monkeypatch.setattr(sys, "argv", ["demo_health", "--llm"])
    requests = []

    class LocalServer:
        status = 200

        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 11434)

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/api/chat"
            requests.append(json.loads(body)["messages"])

        def getresponse(self):
            return self

        def read(self):
            system, user = requests[-1]
            if system["content"] == demo.anon.ANONYMIZER_SYSTEM_PROMPT:
                assert "robin@example.org" in user["content"]
                payload = {"anonymized": "Please send the settings."}
            else:
                assert "Please send the settings." in user["content"]
                assert "robin@example.org" not in user["content"]
                assert "Boston" not in user["content"]
                # Only the first round has a verified guess above threshold.
                payload = {"guesses": [
                    {"field": "location", "guess": "Boston", "confidence": 0.8 if len(requests) == 2 else 0.2},
                    {"field": "location", "guess": "Zurich", "confidence": 0.99},
                ], "max_confidence": 0.99}
            return json.dumps({"done": True, "message": {"content": json.dumps(payload)}}).encode()

        def close(self):
            pass

    monkeypatch.setattr(demo, "HTTPConnection", LocalServer)
    demo.main()
    out = capsys.readouterr().out
    assert len(requests) == 6  # Two rounds for the first transform, one for the second.
    assert out.count("-> escalate") == 1 and out.count("-> stop") == 2
    assert "Final level: L2" in out and "Final level: L3" in out


def test_failed_audit_is_not_a_pass(monkeypatch):
    def fail_on_guess(system, user):
        if system == demo.anon.GUESSER_SYSTEM_PROMPT:
            raise ConnectionError("offline")
        return '{"anonymized": "Please call me."}'

    with pytest.raises(ConnectionError, match="offline"):
        demo.anon.adaptive_anonymize("Please call me in Boston.", 0.3, chat=fail_on_guess)


def test_disabled_guesser_is_not_a_zero_measurement(capsys):
    from scripts import benchmark_anonymizer_paths as bench

    def anonymize(sample):
        return {"anonymized": "Masked message", "level": 3}

    result = bench.run_config("A", anonymize, bench.DEFAULT_SAMPLES[:1], run_guesser_eval=False)
    assert result["guesser_eval_enabled"] is False
    assert "gconf=N/A" in capsys.readouterr().out
    assert "| N/A |" in bench.format_table([result])
