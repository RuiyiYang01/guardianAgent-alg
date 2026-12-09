"""Compare policies on one fictional message. Run with python -m scripts.demo_health."""
from __future__ import annotations

import argparse
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from guardian_policy_agent.db.models import Base, MonitorEvent, PolicyDoc, PolicyStatement
from guardian_policy_agent.service import anonymizer as anon
from guardian_policy_agent.service.decider import (
    CATEGORY_TO_TIER, TIER_THRESHOLDS, decide_for_event,
)

SAMPLES = Path(__file__).resolve().parents[1] / "examples" / "health.json"
DOMAIN = "clinic.example.org"
MODEL = "qwen2.5:3b"

# Each scenario sees one policy version plus an unrelated clause for retrieval.
POLICIES = {
    "clear": dict(
        data_categories=["Health"], purposes=["functionality"], recipients=["first_party"],
        actions=["process"], rights_flag=True, retention_mode="period", legal_basis=["consent"],
        evidence_snippet="With consent, our clinic processes health messages for care, "
                         "deletes them after 30 days and lets you request a copy.",
    ),
    "vague": dict(
        actions=["process", "share"],
        evidence_snippet="We process and share information to improve the services we offer to users.",
    ),
    "study": dict(
        data_categories=["Health"], purposes=["research"], recipients=["service_provider"],
        actions=["share"],
        evidence_snippet="We share health messages with a service provider for research.",
    ),
}
# The first three hold every event field constant. Only policy evidence changes.
CASES = [
    ("clear",   "submit", "process", "first_party",      "functionality"),
    ("vague",   "submit", "process", "first_party",      "functionality"),
    ("missing", "submit", "process", "first_party",      "functionality"),
    ("study",   "fetch",  "share",   "service_provider", "research"),
    ("vague",   "fetch",  "share",   "data_broker",      "advertising"),
]


def decide(category, case):
    """Run the repository's retrieval and AMRSF rule path on an isolated policy."""
    policy, action_type, action, recipient, purpose = case
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        if policy != "missing":
            doc = PolicyDoc(doc_id=policy, domain=DOMAIN)
            doc.statements = [
                PolicyStatement(sid="navigation", data_categories=["cookies"], actions=["store"],
                                evidence_snippet="We store your display language in a cookie."),
                PolicyStatement(sid=policy, **POLICIES[policy]),
            ]
            session.add(doc)
        event = MonitorEvent(
            platform="web", domain=DOMAIN, action_type=action_type, actions=[action],
            data_categories=[category], recipients=[recipient], purposes=[purpose],
        )
        session.add(event)
        session.flush()
        return decide_for_event(session, event.id, top_k=1, use_fast=False, use_cache=False)


class Ollama:
    """Keyless local chat. Request individual guesses, never a pooled confidence."""
    def __init__(self):
        self.candidates = []

    def __call__(self, system, user):
        rewrite = system == anon.ANONYMIZER_SYSTEM_PROMPT
        fields = {
            "field": {"type": "string"}, "guess": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        }
        key = "anonymized" if rewrite else "guesses"
        value = {"type": "string"} if rewrite else {
            "type": "array", "items": {"type": "object", "properties": fields,
                                       "required": list(fields), "additionalProperties": False},
        }
        payload = {
            "model": MODEL, "stream": False, "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": {"type": "object", "properties": {key: value},
                       "required": [key], "additionalProperties": False},
        }
        conn = HTTPConnection("127.0.0.1", 11434, timeout=180)
        try:
            conn.request("POST", "/api/chat", json.dumps(payload), {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Ollama HTTP {response.status}. Run 'ollama pull {MODEL}'.")
            reply = json.loads(response.read())
            if not reply.get("done") or reply.get("done_reason") == "length":
                raise ValueError("Incomplete Ollama response")
            result = json.loads(reply["message"]["content"])[key]
        finally:
            conn.close()

        if rewrite:
            if not isinstance(result, str) or not result.strip():
                raise ValueError("No rewrite returned")
            self.candidates.append(result.strip())
        elif not isinstance(result, list) or any(
            not isinstance(g, dict) or not isinstance(g.get("guess"), str) or not g["guess"].strip()
            or not isinstance(g.get("field"), str) or type(g.get("confidence")) not in (float, int)
            or not 0 <= g["confidence"] <= 1 for g in result
        ):
            raise ValueError("Invalid guess list")
        return json.dumps({key: result})


def transform(text, risk, tier, live):
    level = anon._risk_to_initial_level_banded(risk, tier)
    if not live:
        level = min(level, 3)
        masked = anon.anonymize_text(text, anon.extract_entities(text), level)
        print(f"  L{level} (regex + spaCy, no guesser): {masked}")
        return masked

    print(f"  Requesting a local L{level} rewrite and adversarial check...", flush=True)
    chat = Ollama()
    result = anon.adaptive_anonymize(
        text, risk, initial_level=level, chat=chat,
        context="Health message. Infer the underlying condition, treatment, occupation "
                "and location from remaining clues. Give concrete guesses, not placeholders.",
    )
    for step, proposed in zip(result["guesser_results"], chat.candidates, strict=True):
        candidate = step.get("anonymized", result["anonymized"])
        source = "LLM" if proposed == candidate else f"rule fallback L{min(3, step['level'])}"
        print(f"  L{step['level']} ({source}): {candidate}")
        if step.get("skipped"):
            print("    Level cap reached. This last rewrite was NOT checked.")
            continue
        for guess in step["guesses"]:
            match = "unmatched"
            if guess["verified"]:
                match = ("substring" if guess["guess"].strip().lower() in text.lower()
                         else "word overlap only")
            print(f"    {guess['field']}: {guess['guess']} ({guess['confidence']:.2f}, {match})")
        action = "escalate" if step["can_identify"] else "stop"
        print(f"    Max verified confidence {step['max_confidence']:.2f} "
              f"(threshold {anon.GUESSER_CONFIDENCE_THRESHOLD:.2f}) -> {action}")
    print(f"  Final level: L{result['final_level']} (requested)")
    return result["anonymized"]


def main():
    samples = {s["sample_id"]: s for s in json.loads(SAMPLES.read_text(encoding="utf-8"))}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=samples, default="H07")
    parser.add_argument("--llm", action="store_true", help=f"Use local Ollama ({MODEL}) on transform only")
    args = parser.parse_args()
    try:
        anon._load_spacy()
    except (ImportError, OSError):
        parser.error("Install the demo dependencies and run 'python -m spacy download en_core_web_sm'.")

    sample = samples[args.sample]
    category, text = sample["category"], sample["original_text"]
    tier = CATEGORY_TO_TIER[category]
    allow, deny = TIER_THRESHOLDS[tier]
    print(f"{args.sample} (fictional): {text}")
    print(f"{category}: allow below {allow}, deny from {deny}, otherwise transform.")
    print("Risk = min(1, likelihood x severity x transparency multiplier)")
    if args.llm:
        if os.getenv("VERIFIER_MODE", "lexical").lower() != "lexical":
            parser.error("Use VERIFIER_MODE=lexical for this demo.")
        print(f"Local Ollama: {MODEL}. Only transform cases go to the model.")
    for case in CASES:
        policy, action_type, _, recipient, purpose = case
        print(f"\n[{policy}] {action_type} / {recipient} / {purpose}", flush=True)
        result = decide(category, case)
        evidence = result["evidence"]
        print("  Evidence:", evidence[0]["snippet"] if evidence else "none")
        f = result["risk_factors"]
        print(f"  {f['likelihood']:.2f} x {f['severity']:.4f} x {f['transparency']:.2f} "
              f"=> {result['risk_score']:.4f} -> {result['decision']}", flush=True)
        if result["decision"] == "transform":
            try:
                output = transform(text, result["risk_score"], tier, args.llm)
            except (OSError, HTTPException, RuntimeError, ValueError, KeyError, TypeError) as exc:
                parser.exit(1, f"Verification incomplete: {exc}. Check 'ollama serve' "
                               f"and 'ollama pull {MODEL}'.\n")
            # Evaluate after the loop. Never give reference annotations to the guesser.
            visible = [x for x in sample["sensitive_fields"] if x.casefold() in output.casefold()]
            print("  Annotated spans still visible:", ", ".join(visible) or "none verbatim")


if __name__ == "__main__":
    main()
