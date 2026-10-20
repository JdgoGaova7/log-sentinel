import json

from fastapi.testclient import TestClient

from log_sentinel.application.triage_agent import TechniqueIndex, build
from log_sentinel.entrypoints import api
from tests.fakes import FakeLLM
from tests.test_triage import TECHNIQUES, Embedder

SEQ = {"id": "SSH-1", "dataset": "SSH", "system": "sshd", "name": "x", "label": 1, "flagged": None, "misses": None,
       "lines": [{"text": "Failed password for root from 1.2.3.4", "rank": None, "unseen": False, "expected": []}]}


def test_triage_waits_for_a_person_and_rejects_anonymous_decisions(tmp_path, monkeypatch):
    (tmp_path / "demo.json").write_text(json.dumps([SEQ]))
    monkeypatch.setattr(api, "DATA", tmp_path)
    api.sequences.cache_clear()
    llm = FakeLLM(json_replies=[
        {"summary": "password guessing", "evidence_lines": [1], "verdict": "security incident", "component": "authentication"},
        {"techniques": ["T1110"], "reason": "r"},
        {"actions": [{"description": "block 1.2.3.4", "command": "iptables -A INPUT -s 1.2.3.4 -j DROP"}]},
    ])
    agent = build(llm, TechniqueIndex(Embedder(), TECHNIQUES))
    monkeypatch.setattr(api, "agent", lambda: agent)
    c = TestClient(api.app)
    assert c.get("/sequences").json()[0]["id"] == "SSH-1"
    started = c.post("/sequences/SSH-1/triage").json()
    assert started["techniques"] == ["T1110"] and started["actions"][0]["status"] == "pending"
    assert c.post(f"/triage/{started['thread']}", json=[{"approved": True, "by": ""}]).status_code == 400
    assert c.get("/sequences/nope").status_code == 404
