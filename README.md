# log-sentinel

**Log-based cyber defence on one GPU:** a small transformer that learns what normal logs look like and flags what
doesn't, a test of whether a general LLM could do that job instead, and a triage agent that tells faults from attacks,
maps attacks to MITRE ATT&CK, and proposes actions that wait for a person.

Everything runs locally on an RTX 4060 (8 GB): the detector trains in minutes, the LLM is a 4B model through Ollama.

![Triage of a real SSH brute-force attack](docs/triage.png)

## The paper, and what I added

**LogBERT** (Guo, Yuan & Wu, 2021, [arXiv:2103.04475](https://arxiv.org/abs/2103.04475)) turns each log line into a
template (a "log key") and trains a BERT-style encoder only on normal sequences. It learns two tasks: predicting
masked keys, and keeping normal sequences close together in embedding space. At test time, a sequence is anomalous
when too many of its masked keys aren't among the model's top guesses. No attack examples are needed to train it,
which matters because new attacks don't come with examples.

I rebuilt it from the paper and reproduced its results on HDFS and BGL ([results/detection](results/detection)). Then
I added three questions the paper doesn't ask:

1. **Does it hold up when tested the way it would be deployed?** Train on the past, test on the future.
2. **Could a general LLM do the same job?** The same sequences, a local LLM, precision, false alarms and cost
   ([results/llm](results/llm)).
3. **Can an agent triage the alerts without inventing attacks or acting on its own?** Faults from a supercomputer vs.
   brute force against a real internet-facing SSH server ([results/triage](results/triage)).

## What came out

**The reproduction holds, the benchmark doesn't.** On the paper's random split, LogBERT gets F1 83.2 on HDFS (paper
82.3) and 88.1 on BGL (paper 90.8), ahead of DeepLog as in the paper. But on BGL a one-line rule ("the window contains
a log key never seen in training") scores 96.8. And trained on the earliest logs and tested on later ones, LogBERT
falls to 38 on HDFS and 33 on BGL: new normal behaviour looks anomalous to a model of an older normal.

| test F1 | HDFS random | HDFS chrono | BGL random | BGL chrono |
|---|---:|---:|---:|---:|
| LogBERT (this repo) | **83.2** | 38.1 | 88.1 | 32.6 |
| LogBERT (paper) | 82.3 | – | 90.8 | – |
| DeepLog | 81.8 | 64.3 | 85.6 | 36.3 |
| never-seen-key rule | 53.2 | **74.2** | **96.8** | 35.3 |

**A 1.6M-parameter specialist beats a general LLM where it counts.** On the same 400 sequences per dataset, LogBERT
gets F1 89.8 on HDFS against the LLM's 72.7–76.7. On BGL the LLM with two examples ties on F1 (91.4 vs. 91.0) but
raises four times as many false alarms: on the real stream half of its alerts would be false, against one in five.
It answered with 90%+ confidence every time, and it is about 7,000 to 12,000 times slower.

![The benchmark page](docs/benchmark.png)

**The agent doesn't see attackers in faults, and retrieval gives it the right words.** No design called any of 100
supercomputer faults an attack. But the naive "which ATT&CK technique is this?" prompt put an attack technique on 54%
of *benign* SSH logins and made up ids that don't exist. Asking "fault, attack or nothing?" first took that to 0%.
From memory, the agent called brute force T1078 (Valid Accounts) every time; retrieving candidates from the ATT&CK
catalogue made it T1110 (Brute Force) in 63% of cases. It proposed 597 actions, 197 of them with `sudo`; all of them
waited for a person.

## How it works

```
Loghub logs (HDFS 11.2M lines, BGL 4.7M, SSH 655k)
  -> Drain: each line becomes a log key (template)          HDFS 45 keys, BGL 410, SSH 44
  -> sequences: HDFS by block, BGL by 5-minute window       575,061 and 14,494 sequences
  -> LogBERT: 2-layer transformer, trained on 5,000 normal sequences; mask ratio, g and r tuned on validation
  -> per line: how surprised the model was when that key was masked alone

Flagged sequence
  -> triage agent (LangGraph): assess -> [ATT&CK lookup, only for attacks] -> propose -> interrupt for a person
```

- **Clean architecture:**
  - `domain/` is plain Python: sequences and splits, the top-*g* / *r* rule and metrics, what an action may do,
    ground truth.
  - `application/` has LogBERT, the baselines, the LLM detector and the agent.
  - `adapters/` talk to Loghub's files, Drain, Ollama and ATT&CK.
  - `entrypoints/api.py` is FastAPI.
  - Tests use fake models and run without a GPU, Ollama or the datasets.
- **React console** (`web/`): a SOC-style queue, the log lines coloured by how unexpected each one was to LogBERT
  (hover for what it expected instead), and the triage panel with approve/reject and the reviewer's name.
- **DVC:** [`dvc.yaml`](dvc.yaml) chains download → parse → sequences → LogBERT and baselines for each dataset and
  split, with the metrics files tracked: `dvc metrics show` lists every number, `dvc metrics diff` compares runs.
- **CI for GitHub Actions** ([`ci/github-actions.yml`](ci/github-actions.yml)): lint (ruff), the tests with CPU-only
  PyTorch, and the console's production build. To turn it on in a fork, copy it to `.github/workflows/ci.yml`.

![Log lines coloured by surprise](docs/hdfs.png)

## Run it

You need [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) and Node 20+. A CUDA GPU makes training take
minutes instead of hours.

```bash
ollama pull qwen3:4b-instruct && ollama pull nomic-embed-text
./run.sh data       # download Loghub (Zenodo, ~250 MB), parse with Drain, build sequences and splits
./run.sh detect     # LogBERT + baselines on HDFS and BGL, random and chronological (about 1.5 h on an RTX 4060)
./run.sh ollama     # in another terminal
./run.sh llm        # LogBERT vs. the LLM
./run.sh triage     # the triage evaluation (downloads ATT&CK's STIX data)
./run.sh demo       # the console's sample set
./run.sh api        # http://localhost:8000
./run.sh web        # http://localhost:5174
./run.sh test
```

Or with DVC: `dvc repro` runs the detection pipeline, and `dvc remote add -d local /some/folder && dvc push` keeps the
data and models out of git but versioned.

## What didn't work

- **The paper's mask ratio.** With 50% of keys masked, LogBERT got F1 72 on HDFS. The paper tunes the ratio on
  validation, so I did too: it kept improving up to 90% (F1 83). With nine in ten keys hidden, the model mostly learns
  which keys are normal at each position. That's a finding about the method, not a trick.
- **My first split.** Anomalies met while collecting the 5,000 normal training sequences all landed at the start of the
  remaining data, so the random split's validation set was 47% anomalous instead of 12%. Shuffling the rest fixed it.
- **BGL in one GPU batch.** 1,024 windows of 512 keys don't fit in 8 GB; batching by a token budget does.
- **Raw BGL windows in an LLM prompt.** Some 5-minute windows have hundreds of distinct messages, more than 16,000
  tokens; Ollama refused them. Each distinct message once, with its count, capped at 60, fits.
- **Unbounded structured output.** The 4B model sometimes kept adding technique ids to its JSON list until a request
  ran for ten minutes. A 1,024-token cap per reply fixed it; the 10 runs it cut short are reported, not hidden.
- **My hypothesis about the agent.** I expected it to see attacks in hardware faults. It didn't; it saw them in normal
  logins, and only with the naive prompt.

## Credits and licenses

- Logs: [Loghub](https://github.com/logpai/loghub) (Zenodo record 8196385, CC BY 4.0): Zhu et al., *Loghub: A Large
  Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023. HDFS: Xu et al., SOSP 2009. BGL: Oliner &
  Stearley, DSN 2007. Not redistributed here except short excerpts in the evaluation results.
- LogBERT: Guo, Yuan & Wu, *LogBERT: Log Anomaly Detection via BERT*, 2021. Independent reimplementation.
- MITRE ATT&CK: © The MITRE Corporation. This work is reproduced and distributed with the permission of The MITRE
  Corporation. Downloaded at run time from MITRE's [attack-stix-data](https://github.com/mitre-attack/attack-stix-data).
- Drain: He et al., ICWS 2017, via [drain3](https://github.com/logpai/Drain3).
- Code: MIT.
