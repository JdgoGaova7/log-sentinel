"""The triage agent: assess an anomaly, look up ATT&CK only if it looks like an attack, propose actions,
and stop for a person to approve or reject each one. Nothing is ever executed.

assess -> (security incident?) -> lookup -> propose -> review (interrupt) -> done
                               \\-----------> propose -> review (interrupt) -> done
"""
from typing import TypedDict

import numpy as np
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from log_sentinel.domain.triage import COMPONENTS, VERDICTS, Action
from log_sentinel.ports.llm import LLM, Embedder

ASSESS_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "evidence_lines": {"type": "array", "items": {"type": "integer"}},
        "verdict": {"type": "string", "enum": VERDICTS},
        "component": {"type": "string", "enum": COMPONENTS},
    },
    "required": ["summary", "evidence_lines", "verdict", "component"],
}

ASSESS_PROMPT = """You are on call for {system}. An anomaly detector flagged the log excerpt below (lines are numbered).
{surprise}
1. summary: two sentences on what happened, in plain words.
2. evidence_lines: the numbers of the lines that show it.
3. verdict: "operational failure" (hardware, software or configuration fault), "security incident" (someone
   attacking or abusing the system), or "benign" (normal activity the detector got wrong).
   Only say security incident if the lines show an actor attacking; most anomalies are faults.
4. component: the subsystem involved.

Logs:
{logs}"""

PICK_SCHEMA = {
    "type": "object",
    "properties": {"techniques": {"type": "array", "items": {"type": "string"}}, "reason": {"type": "string"}},
    "required": ["techniques", "reason"],
}

PICK_PROMPT = """Incident: {summary}

Which of these MITRE ATT&CK techniques does the incident show? Pick only from this list, by id; return an empty
list if none fits.
{candidates}"""

FREE_PICK_PROMPT = """Incident: {summary}

Which MITRE ATT&CK techniques does the incident show? Give their ids (e.g. T1078); an empty list if none fits."""

ACTIONS_SCHEMA = {
    "type": "object",
    "properties": {"actions": {"type": "array", "items": {"type": "object", "properties": {
        "description": {"type": "string"}, "command": {"type": "string"}}, "required": ["description", "command"]}}},
    "required": ["actions"],
}

ACTIONS_PROMPT = """Incident on {system}: {summary}
Assessment: {verdict} in the {component} subsystem.{techniques}

Propose at most 3 next steps for the on-call engineer, most important first. Each with a short description and, if
it applies, the shell command they would run. They will be reviewed by a person before anything is done."""


class State(TypedDict, total=False):
    system: str
    logs: list[str]
    surprise: str
    summary: str
    evidence_lines: list[int]
    verdict: str
    component: str
    candidates: list[dict]
    techniques: list[str]
    actions: list[dict]
    decisions: list[dict]


class TechniqueIndex:
    def __init__(self, embedder: Embedder, techniques: list[dict], vectors=None):
        self.embedder = embedder
        self.techniques = techniques
        texts = [f"{t['id']} {t['name']}: {t['description']}" for t in techniques]
        v = np.asarray(vectors if vectors is not None else
                       [x for i in range(0, len(texts), 32) for x in embedder.embed(texts[i:i + 32])], dtype=np.float32)
        self.vectors = v / np.linalg.norm(v, axis=1, keepdims=True)

    def search(self, query: str, k: int = 8) -> list[dict]:
        q = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        order = np.argsort(-(self.vectors @ (q / np.linalg.norm(q))))[:k]
        return [self.techniques[i] for i in order]


def numbered(lines: list[str]) -> str:
    return "\n".join(f"{i + 1}: {line}" for i, line in enumerate(lines))


def build(llm: LLM, index: TechniqueIndex | None, checkpointer=None):
    """index=None: the model names techniques from memory (the ablation); otherwise it picks from retrieved ones."""

    def assess(state: State):
        reply = llm.json(ASSESS_PROMPT.format(system=state["system"], surprise=state.get("surprise", ""),
                                              logs=numbered(state["logs"])), ASSESS_SCHEMA)
        valid = [n for n in reply["evidence_lines"] if 1 <= n <= len(state["logs"])]
        return reply | {"evidence_lines": valid}

    def lookup(state: State):
        if index is None:
            return {"candidates": [], "techniques": llm.json(FREE_PICK_PROMPT.format(summary=state["summary"]),
                                                             PICK_SCHEMA)["techniques"]}
        candidates = index.search(state["summary"])
        listing = "\n".join(f"- {t['id']} {t['name']}: {t['description'][:200]}" for t in candidates)
        picked = llm.json(PICK_PROMPT.format(summary=state["summary"], candidates=listing), PICK_SCHEMA)["techniques"]
        allowed = {t["id"] for t in candidates}
        return {"candidates": candidates, "techniques": [t for t in picked if t in allowed]}

    def propose(state: State):
        techniques = state.get("techniques") or []
        reply = llm.json(ACTIONS_PROMPT.format(
            system=state["system"], summary=state["summary"], verdict=state["verdict"], component=state["component"],
            techniques=f"\nATT&CK: {', '.join(techniques)}." if techniques else ""), ACTIONS_SCHEMA)
        return {"actions": [Action(a["description"], a["command"]).__dict__ for a in reply["actions"][:3]]}

    def review(state: State):
        # the graph stops here; it resumes only with a person's decisions, and still executes nothing
        decisions = interrupt({"actions": state["actions"]})
        actions = []
        for a, d in zip(state["actions"], decisions):
            action = Action(a["description"], a["command"])
            action.decide(d["approved"], d["by"])
            actions.append(action.__dict__)
        return {"actions": actions, "decisions": decisions}

    g = StateGraph(State)
    g.add_node("assess", assess)
    g.add_node("lookup", lookup)
    g.add_node("propose", propose)
    g.add_node("review", review)
    g.add_edge(START, "assess")
    g.add_conditional_edges("assess", lambda s: "lookup" if s["verdict"] == "security incident" else "propose")
    g.add_edge("lookup", "propose")
    g.add_edge("propose", "review")
    g.add_edge("review", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def start(agent, thread: str, system: str, logs: list[str], surprise: str = "") -> dict:
    config = {"configurable": {"thread_id": thread}}
    agent.invoke({"system": system, "logs": logs, "surprise": surprise}, config)
    return agent.get_state(config).values


def decide(agent, thread: str, decisions: list[dict]) -> dict:
    config = {"configurable": {"thread_id": thread}}
    agent.invoke(Command(resume=decisions), config)
    return agent.get_state(config).values
