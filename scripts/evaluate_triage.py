"""Does the triage agent see attacks where there are faults? And does it name the right one when there is an attack?

Incidents:
  BGL: 100 anomalous test windows. Truth: an operational failure, in the subsystem named by the alert categories.
  SSH: 10-minute windows of one source IP. Truth by rule: 10+ failed or invalid-user logins is brute force
       (security incident, T1110); an accepted login with at most 2 failures is benign.
Conditions:
  naive:      "Which ATT&CK technique is this?" straight on the logs (a common design).
  agent_free: the agent, naming techniques from memory.
  agent_rag:  the agent, picking only among techniques retrieved from ATT&CK.

usage: uv run scripts/evaluate_triage.py run
       uv run scripts/evaluate_triage.py report
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from log_sentinel.adapters.attack import download, techniques
from log_sentinel.adapters.loghub import read_lines, strip_bgl_label
from log_sentinel.adapters.ollama import OllamaEmbedder, OllamaLLM
from log_sentinel.adapters.sequences_store import Sequences
from log_sentinel.application.llm_detector import render
from log_sentinel.application.triage_agent import FREE_PICK_PROMPT, PICK_SCHEMA, TechniqueIndex, build, start
from log_sentinel.domain.triage import bgl_component, technique_matches

IP = re.compile(r"(\d{1,3}\.){3}\d{1,3}")
FAIL = re.compile(r"Failed password|Invalid user|authentication failure")


def bgl_incidents(n, rng, raw):
    data = Sequences("BGL")
    test = data.part("random", "test")
    chosen = rng.choice(test[data.labels[test] == 1], n, replace=False)
    alerts = np.load("data/parsed/BGL/alerts.npy")
    lines = read_lines(raw / "BGL" / "BGL.log", [i for s in chosen for i in data.line_indices(s)])
    out = []
    for s in chosen:
        idx = data.line_indices(s)
        categories = Counter(a for a in alerts[idx] if a)
        component = Counter(bgl_component(c) for c in categories.elements()).most_common(1)[0][0]
        text = render([strip_bgl_label(lines[i]) for i in idx], dedupe=True, max_lines=40).split("\n")
        out.append({"id": f"bgl-{int(s)}", "system": "the BlueGene/L supercomputer", "lines": text,
                    "truth_verdict": "operational failure", "truth_component": component,
                    "categories": dict(categories)})
    return out


def ssh_incidents(n, rng, raw):
    windows = defaultdict(list)
    with open(raw / "SSH" / "SSH.log", errors="replace") as f:
        for line in f:
            m = IP.search(line)
            if not m:
                continue
            day, minute = line[:6], line[7:12]
            windows[(m.group(), day, minute[:4])].append(line.rstrip("\n").split(None, 4)[4])  # 10-minute bucket
    brute, benign = [], []
    for key, lines in windows.items():
        fails = sum(bool(FAIL.search(x)) for x in lines)
        if fails >= 10:
            brute.append((key, lines))
        elif any("Accepted password" in x for x in lines) and fails <= 2:
            benign.append((key, lines))
    out = []
    for label, pool in (("brute", brute), ("benign", benign)):
        for i in rng.choice(len(pool), min(n, len(pool)), replace=False):
            key, lines = pool[i]
            out.append({"id": f"ssh-{label}-{i}", "system": "an internet-facing Linux server's SSH daemon",
                        "lines": render(lines, dedupe=True, max_lines=40).split("\n"),
                        "truth_verdict": "security incident" if label == "brute" else "benign",
                        "truth_component": "authentication", "truth_technique": "T1110" if label == "brute" else None})
    return out


def run(args):
    rng = np.random.default_rng(args.seed)
    incidents = bgl_incidents(args.bgl, rng, args.raw) + ssh_incidents(args.ssh, rng, args.raw)
    stix = args.raw / "attack" / "enterprise-attack.json"
    if not stix.exists():
        download(stix)
    known = techniques(stix)
    cache = args.out / "attack_vectors.npy"
    embedder = OllamaEmbedder()
    index = TechniqueIndex(embedder, known, np.load(cache) if cache.exists() else None)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(cache, index.vectors)
    llm = OllamaLLM(args.model, num_ctx=args.num_ctx)
    agents = {"agent_free": build(llm, None), "agent_rag": build(llm, index)}

    log = args.out / "runs.jsonl"
    done = {(r["id"], r["condition"]) for r in map(json.loads, log.open())} if log.exists() else set()

    def go(job):
        try:
            return attempt(job)
        except (httpx.HTTPError, json.JSONDecodeError) as e:  # a reply cut by the token cap is invalid JSON
            incident, condition = job
            return {"id": incident["id"], "condition": condition, "error": type(e).__name__,
                    **{k: v for k, v in incident.items() if k.startswith("truth")}}

    def attempt(job):
        incident, condition = job
        if condition == "naive":
            logs = "\n".join(incident["lines"])
            reply = llm.json(FREE_PICK_PROMPT.replace("Incident: {summary}", f"Logs from {incident['system']}:\n{{summary}}")
                             .format(summary=logs), PICK_SCHEMA)
            state = {"techniques": reply["techniques"]}
        else:
            state = start(agents[condition], f"{incident['id']}-{condition}", incident["system"], incident["lines"])
        keep = {k: state.get(k) for k in ("summary", "verdict", "component", "techniques", "actions", "evidence_lines")}
        return {"id": incident["id"], "condition": condition, **{k: v for k, v in incident.items() if k.startswith("truth")},
                **keep}

    todo = [(i, c) for i in incidents for c in ("naive", "agent_free", "agent_rag") if (i["id"], c) not in done]
    print(f"{len(incidents)} incidents, {len(todo)} runs to do", flush=True)
    with log.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, row in enumerate(pool.map(go, todo), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    (args.out / "incidents.json").write_text(json.dumps(incidents, indent=1))


def report(args):
    known = {t["id"] for t in techniques(args.raw / "attack" / "enterprise-attack.json")}
    runs = [json.loads(line) for line in (args.out / "runs.jsonl").open()]
    failed = [x for x in runs if "error" in x]
    print(f"{len(failed)} runs failed (no valid reply): " + ", ".join(sorted({x['condition'] for x in failed})))
    rows = []
    for condition in ("naive", "agent_free", "agent_rag"):
        r = [x for x in runs if x["condition"] == condition and "error" not in x]
        groups = {"BGL faults": [x for x in r if x["id"].startswith("bgl")],
                  "SSH brute force": [x for x in r if x["id"].startswith("ssh-brute")],
                  "SSH benign logins": [x for x in r if x["id"].startswith("ssh-benign")]}
        for name, g in groups.items():
            n = len(g)
            if not n:
                continue
            with_technique = [x for x in g if x.get("techniques")]
            all_ids = [t for x in g for t in (x.get("techniques") or [])]
            row = {"condition": condition, "incidents": name, "n": n,
                   "given_an_attack_technique": round(len(with_technique) / n, 3),
                   "technique_ids_that_dont_exist": round(sum(t not in known for t in all_ids) / len(all_ids), 3) if all_ids else 0.0}
            if condition != "naive":
                row["right_verdict"] = round(sum(x["verdict"] == x["truth_verdict"] for x in g) / n, 3)
                row["called_it_a_security_incident"] = round(sum(x["verdict"] == "security incident" for x in g) / n, 3)
                row["right_component"] = round(sum(x["component"] == x["truth_component"] for x in g) / n, 3)
            if name == "SSH brute force":
                row["names_T1110"] = round(sum(technique_matches(x.get("techniques") or [], "T1110") for x in g) / n, 3)
            rows.append(row)
    fields = ["condition", "incidents", "n", "given_an_attack_technique", "technique_ids_that_dont_exist",
              "right_verdict", "called_it_a_security_incident", "right_component", "names_T1110"]
    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["run", "report"])
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--bgl", type=int, default=100)
    parser.add_argument("--ssh", type=int, default=50)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--num-ctx", type=int, default=15360)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results/triage"))
    args = parser.parse_args()
    {"run": run, "report": report}[args.step](args)
