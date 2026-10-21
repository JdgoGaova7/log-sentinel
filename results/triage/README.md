# A triage agent that proposes, never acts, and doesn't invent attacks

After the detector flags something, someone has to decide what it is and what to do. The agent
([`application/triage_agent.py`](../../src/log_sentinel/application/triage_agent.py), LangGraph):

1. **assess:** a two-sentence summary citing line numbers, a verdict (*operational failure*, *security incident* or
   *benign*) and the subsystem involved;
2. **lookup:** only for a security incident, retrieve candidate techniques from MITRE ATT&CK (706 current Enterprise
   techniques, official STIX data, embedded with `nomic-embed-text`) and pick among them;
3. **propose:** up to three next steps, each with a command if one applies;
4. **review:** the graph stops (`interrupt`) until a named person approves or rejects each step. Approving records the
   decision; nothing is executed in any case.

```
uv run scripts/evaluate_triage.py run       # runs.jsonl, incidents.json
uv run scripts/evaluate_triage.py report    # summary.csv
```

## The test

- **100 BGL faults:** anomalous windows from the supercomputer's test set. Ground truth: an operational failure, never
  an attack.
- **50 SSH brute-force incidents:** 10-minute windows from one source IP with 10 or more failed or invalid-user logins,
  from a real internet-facing server in Loghub. Ground truth: a security incident, ATT&CK T1110 (Brute Force).
- **50 benign SSH logins:** a window with an accepted login and at most two failures. Ground truth: benign.

The SSH labels come from that rule, not from an analyst; it is a clear-cut definition, but a definition.

The same incidents go through three designs:

- **naive:** "Which MITRE ATT&CK techniques does this show? Give their ids; an empty list if none fits", straight on
  the logs.
- **agent, from memory:** the agent above, but in step 2 the model names techniques without retrieval.
- **agent, with retrieval:** the agent above, choosing only among the 8 techniques retrieved for its summary.

## Results

([`summary.csv`](summary.csv); 10 of the 600 runs got no valid reply and are left out: 8 naive, 1 of each agent)

| | BGL faults | SSH brute force | SSH benign logins |
|---|---|---|---|
| **naive prompt** | attack technique given: **0%** | names T1110: **35%** (T1078 more often) | attack technique given: **54%**; 9% of the ids don't exist |
| **agent, from memory** | called a security incident: **0%** (96% operational failure) | security incident: 82%; names T1110: **0%** (always T1078, Valid Accounts) | security incident: **0%** (100% benign) |
| **agent, with retrieval** | called a security incident: **0%** (95% operational failure) | security incident: 78%; names T1110 or T1110.001: **63%** | security incident: **0%** (100% benign) |

## What I take from it

- **Nobody mistook a hardware fault for an attack.** I expected the naive prompt to dress BGL's kernel errors up as
  intrusions; it never did. Given "an empty list if none fits", a 4B model leaves cache parity errors alone.
- **The naive prompt invents attacks where logs look like security.** On *benign* SSH sessions (someone logging in
  normally) it gave an attack technique more than half the time, mostly T1078 Valid Accounts, and three of its ids
  don't exist (`TA1021`, `T1043`, `T1041.001`). Asking first "is this an attack, a fault or nothing?" took that to 0%.
- **From memory, the model names the wrong technique.** On brute force the agent knew it was an attack 82% of the
  time but always called it T1078 (logging in with valid accounts), never T1110 (guessing passwords). Retrieving
  candidates from the ATT&CK catalogue fixed that: 63% T1110 or its sub-technique Password Guessing, and no invented
  ids. **Retrieval is what turns the agent's guess into the analyst's vocabulary.**
- **The misses are verdicts, not descriptions.** In 7 brute-force windows the retrieval agent wrote an accurate summary
  ("a single IP repeatedly attempted to log in with invalid usernames: admin, support, ubnt…") and then called it
  benign, apparently because every attempt failed. A failed attack is still an attack; that's a prompt to improve.
- **Why a person approves.** The agents proposed 597 actions, all with a command; 197 start with `sudo` (blocking IPs
  with `iptables`, editing `sshd_config`, restarting services). Most are reasonable; none should run because a 4B
  model said so.
- **The component is the weak spot, partly my labels'.** 31% right on BGL. The ground truth comes from the alert
  category prefix (KERN… means the kernel raised it), and most windows are kernel-raised hardware errors (TLB and
  cache parity); the agent often answers "hardware monitoring" for those. Both readings are defensible.

## Caveats

- One model (qwen3:4b-instruct), one prompt per design, 200 incidents. The 10 failed runs (no valid JSON within the
  1,024-token cap, mostly the naive prompt looping over technique ids) would count against the naive design.
- SSH incidents are labelled by a rule; real analysts would also look at the source IPs, timing and other hosts.
- A dataset with labelled multi-step attacks (for example AIT-LDS, CC BY-NC-SA) would test more techniques than brute
  force. That's the obvious next step.

ATT&CK data: © The MITRE Corporation. This work is reproduced and distributed with the permission of The MITRE
Corporation.
