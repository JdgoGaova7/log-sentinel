import pytest

from log_sentinel.application.triage_agent import TechniqueIndex, build, decide, start
from log_sentinel.domain.triage import Action, bgl_component, technique_matches
from tests.fakes import FakeLLM


class Embedder:
    def embed(self, texts):
        return [[t.lower().count(c) + 1e-3 for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts]


TECHNIQUES = [{"id": "T1110", "name": "Brute Force", "description": "guess passwords", "tactics": []},
              {"id": "T1046", "name": "Network Service Discovery", "description": "scan ports", "tactics": []}]


def test_actions_need_a_named_person_and_are_decided_once():
    a = Action("block the ip", "iptables -A INPUT -s 1.2.3.4 -j DROP")
    with pytest.raises(ValueError):
        a.decide(True, by="")
    a.decide(True, by="juan")
    assert a.status == "approved"
    with pytest.raises(ValueError):
        a.decide(False, by="juan")


def test_ground_truth_helpers():
    assert bgl_component("KERNDTLB") == "kernel" and bgl_component("LINKDISC") == "network"
    assert technique_matches(["T1110.001"], "T1110") and not technique_matches(["T1078"], "T1110")


def test_a_fault_skips_attack_lookup_and_waits_for_a_person():
    llm = FakeLLM(json_replies=[
        {"summary": "cache parity errors", "evidence_lines": [1, 9], "verdict": "operational failure", "component": "kernel"},
        {"actions": [{"description": "check the node", "command": ""}]},
    ])
    agent = build(llm, TechniqueIndex(Embedder(), TECHNIQUES))
    state = start(agent, "t1", "BGL", ["parity error corrected", "parity error corrected"])
    assert state["evidence_lines"] == [1]  # line 9 doesn't exist
    assert "techniques" not in state and state["actions"][0]["status"] == "pending"
    state = decide(agent, "t1", [{"approved": False, "by": "juan"}])
    assert state["actions"][0]["status"] == "rejected"


def test_an_attack_can_only_get_retrieved_techniques():
    llm = FakeLLM(json_replies=[
        {"summary": "many failed password attempts", "evidence_lines": [1], "verdict": "security incident",
         "component": "authentication"},
        {"techniques": ["T1110", "T9999"], "reason": "guessing"},
        {"actions": [{"description": "block the source", "command": "iptables ..."}]},
    ])
    agent = build(llm, TechniqueIndex(Embedder(), TECHNIQUES))
    state = start(agent, "t2", "SSH", ["Failed password for root"])
    assert state["techniques"] == ["T1110"]  # T9999 wasn't among the candidates
