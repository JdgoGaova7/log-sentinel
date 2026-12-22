# Specialist vs. general LLM: why not just ask a chatbot whether the logs look wrong?

The same question I asked in my bird-identification project
([bioclip-colombia](https://github.com/JdgoGaova7/bioclip-colombia)), now for logs. A local LLM (qwen3:4b-instruct,
through Ollama) gets each sequence and answers "anomalous or normal?", with a reason and a confidence. LogBERT answers the same sequences.

```
uv run --group ml scripts/evaluate_llm.py HDFS_v1 --shots 0     # summary_*.json, answers_*.jsonl
uv run --group ml scripts/evaluate_llm.py BGL --shots 2
```

- **Sample:** 200 normal + 200 anomalous sequences from the test set of the random split, the same ones for both.
  A balanced sample flatters any detector's precision, so I also project it to the real share of anomalies (3% of HDFS
  blocks, 11% of BGL windows) from its recall and false-positive rate.
- **What the LLM sees:**
  - HDFS: the raw lines of the block, about 19 of them.
  - BGL: each distinct message of the 5-minute window once, with how many times it appeared (up to 60, cut at 200
    characters), because the raw windows don't fit its context.
  - BGL's first column, the alert label, is removed: it is the answer.
- **Two prompts:** zero-shot, and with 2 labelled examples of each class from the validation set.

## Results

| | recall | false positives | F1 (sample) | precision at the real rate | time per sequence |
|---|---:|---:|---:|---:|---:|
| **HDFS · LogBERT** | 81.5% | **0.0%** | **89.8** | **100%** | **0.5 ms** |
| HDFS · LLM, zero-shot | 64.0% | 12.0% | 72.7 | 14% | 3.6 s |
| HDFS · LLM, 2 examples each | 66.0% | 6.0% | 76.7 | 25% | 6.0 s |
| **BGL · LogBERT** | 86.0% | **3.0%** | 91.0 | **78%** | **0.9 ms** |
| BGL · LLM, zero-shot | 94.5% | 24.0% | 86.5 | 33% | 6.5 s |
| BGL · LLM, 2 examples each | 93.5% | 11.0% | **91.4** | 51% | 11.0 s |

([`summary_*.json`](.), every answer and its reason in [`answers_*.jsonl`](.))

## What I take from it

- **On HDFS the specialist wins outright.** HDFS logs are terse block-replication messages. The LLM doesn't know what
  normal looks like there, so it calls routine events failures: "the block is marked as invalid and deleted from all
  storage locations, which indicates a failure". In HDFS, deleting a block's replicas is housekeeping.
- **On BGL the LLM ties on F1, and that's still not good enough.** BGL messages explain themselves ("fatal error",
  "failed to read"), which is exactly what an LLM reads well. With two examples per class it matches LogBERT's F1. But
  it raises four times as many false alarms (11% vs. 3%). On the real stream, where 11% of windows are anomalous,
  half of its alerts would be false, against one in five for LogBERT.
- **Its confidence says nothing.** It answered with confidence 90 or more on all 400 HDFS sequences, right or wrong.
  That's the same pattern as the vision-language model in my bird-identification project: no threshold separates
  its good answers from its bad ones.
- **Cost decides it anyway.** LogBERT scores a sequence in under a millisecond on the GPU. The LLM takes seconds, about
  7,000 to 12,000 times longer. The 575,000 HDFS blocks of this dataset would keep the LLM busy for more than a
  week even with three requests at a time; LogBERT scores them in about 12 seconds.
- **So the LLM's job is to explain, not to watch.** The detector picks the handful of sequences worth a look; the LLM
  writes the summary for a person (see [results/triage](../triage)).

## Caveats

- One small model (4B), one prompt wording, 400 sequences per dataset. A larger or cloud model would do better; the
  cost gap would stay.
- LLM times are the median per request with three requests sharing the GPU; LogBERT's are per sequence in batches.
  Both are what each setup achieves on this machine.
- The sample comes from the random split, where LogBERT is at its best (see [results/detection](../detection) for what
  happens chronologically). The LLM needs no training data, so that collapse doesn't apply to it.
