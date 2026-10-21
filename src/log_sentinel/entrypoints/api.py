"""HTTP API for the console.

GET  /sequences              the demo queue (HDFS sessions, BGL windows, SSH incidents)
GET  /sequences/{id}         its lines, with how surprising each one was to LogBERT
POST /sequences/{id}/triage  run the triage agent; it stops with actions pending a person's decision
POST /triage/{thread}        approve or reject each pending action (nothing is executed either way)
GET  /results                the evaluation numbers behind the README
"""
import json
import os
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

DATA = Path(os.environ.get("SENTINEL_DATA", "data"))
RESULTS = Path(os.environ.get("SENTINEL_RESULTS", "results"))
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")

app = FastAPI(title="log-sentinel")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5174"], allow_methods=["*"], allow_headers=["*"])


@lru_cache
def sequences() -> dict:
    return {s["id"]: s for s in json.loads((DATA / "demo.json").read_text())}


@lru_cache
def agent():
    import numpy as np

    from log_sentinel.adapters.attack import techniques
    from log_sentinel.adapters.ollama import OllamaEmbedder, OllamaLLM
    from log_sentinel.application.triage_agent import TechniqueIndex, build

    known = techniques(DATA / "raw" / "attack" / "enterprise-attack.json")
    cache = RESULTS / "triage" / "attack_vectors.npy"  # written by scripts/evaluate_triage.py; built here if missing
    index = TechniqueIndex(OllamaEmbedder(url=OLLAMA), known, np.load(cache) if cache.exists() else None)
    return build(OllamaLLM("qwen3:4b-instruct", url=OLLAMA, num_ctx=15360), index)


def summary(s: dict) -> dict:
    return {k: s.get(k) for k in ("id", "dataset", "name", "label", "flagged", "misses", "r", "start", "length")}


@app.get("/health")
def health():
    return {"sequences": len(sequences())}


@app.get("/sequences")
def list_sequences(dataset: str | None = None):
    return [summary(s) for s in sequences().values() if dataset in (None, s["dataset"])]


@app.get("/sequences/{sid}")
def get_sequence(sid: str):
    s = sequences().get(sid)
    if not s:
        raise HTTPException(404, f"no sequence {sid}")
    return s


@app.post("/sequences/{sid}/triage")
def triage(sid: str):
    from log_sentinel.application.llm_detector import render
    from log_sentinel.application.triage_agent import start

    s = get_sequence(sid)
    lines = [line["text"] for line in s["lines"]]
    if s["dataset"] != "SSH":
        lines = render(lines, dedupe=s["dataset"] == "BGL", max_lines=40).split("\n")
    surprising = [line["text"] for line in s["lines"] if line.get("rank") and line["rank"] > 3][:5]
    hint = ("The detector found these lines unexpected:\n" + "\n".join(surprising)) if surprising else ""
    thread = uuid.uuid4().hex
    state = start(agent(), thread, s["system"], lines, hint)
    return {"thread": thread, "lines": lines} | {k: state.get(k) for k in
                                                 ("summary", "verdict", "component", "techniques", "evidence_lines", "actions")}


class Decision(BaseModel):
    approved: bool
    by: str


@app.post("/triage/{thread}")
def decide(thread: str, decisions: list[Decision]):
    from log_sentinel.application.triage_agent import decide as resume

    try:
        state = resume(agent(), thread, [d.model_dump() for d in decisions])
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"actions": state["actions"]}


@app.get("/results")
def results():
    out = {}
    for path in sorted(RESULTS.rglob("*.json")):
        if path.name.startswith(("logbert_", "baselines_", "summary_")):
            out[path.relative_to(RESULTS).as_posix()] = json.loads(path.read_text())
    return out
