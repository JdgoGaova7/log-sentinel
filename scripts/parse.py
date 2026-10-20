"""Parse a Loghub dataset into log keys with Drain.

Writes data/parsed/<name>/: keys.npy (one key per line), ts.npy, templates.json, and per dataset:
HDFS_v1 sessions.npz (line -> block), BGL alerts.npy (alert category per line, "" if normal).

usage: uv run scripts/parse.py HDFS_v1 BGL SSH
"""
import argparse
import json
from pathlib import Path

import numpy as np

from log_sentinel.adapters.drain import miner
from log_sentinel.adapters.loghub import bgl_lines, hdfs_lines, ssh_lines


def main(args):
    for name in args.names:
        out = args.parsed / name
        out.mkdir(parents=True, exist_ok=True)
        m = miner()
        keys, ts, extra = [], [], []
        raw = args.raw / name
        if name == "HDFS_v1":
            lines = ((t, msg, blocks) for t, msg, blocks in hdfs_lines(raw / "HDFS.log"))
        elif name == "BGL":
            lines = bgl_lines(raw / "BGL.log")
        else:
            lines = ((t, msg, None) for t, msg in ssh_lines(raw / "SSH.log"))
        for t, msg, info in lines:
            keys.append(m.add_log_message(msg)["cluster_id"])
            ts.append(t)
            extra.append(info)
        np.save(out / "keys.npy", np.array(keys, dtype=np.int32))
        np.save(out / "ts.npy", np.array(ts, dtype=np.float64))
        templates = {c.cluster_id: c.get_template() for c in m.drain.clusters}
        (out / "templates.json").write_text(json.dumps(templates, indent=1))
        if name == "HDFS_v1":
            block_ids = {}
            line_idx, block_idx = [], []
            for i, blocks in enumerate(extra):
                for b in dict.fromkeys(blocks):  # a line can name several blocks; it belongs to each
                    line_idx.append(i)
                    block_idx.append(block_ids.setdefault(b, len(block_ids)))
            np.savez(out / "sessions.npz", line=np.array(line_idx, dtype=np.int64),
                     block=np.array(block_idx, dtype=np.int32), names=np.array(list(block_ids)))
        if name == "BGL":
            np.save(out / "alerts.npy", np.array([a or "" for a in extra]))
        print(f"{name}: {len(keys):,} lines, {len(templates)} keys")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--parsed", type=Path, default=Path("data/parsed"))
    main(parser.parse_args())
