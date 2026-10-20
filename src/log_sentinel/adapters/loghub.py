"""Reading Loghub's raw logs: where the message starts, the timestamp, and the label of each line or session."""
import csv
import re
from datetime import datetime
from pathlib import Path

BLOCK = re.compile(r"blk_-?\d+")


def hdfs_lines(path: Path):
    """(timestamp, message, block ids) per line. 081109 203518 143 INFO dfs.DataNode$...: message"""
    with open(path, errors="replace") as f:
        for line in f:
            date, time, _pid, _level, rest = line.rstrip("\n").split(" ", 4)
            ts = datetime.strptime(date + time, "%y%m%d%H%M%S").timestamp()
            yield ts, rest, BLOCK.findall(rest)


def hdfs_labels(path: Path) -> dict[str, int]:
    with open(path) as f:
        return {row["BlockId"]: int(row["Label"] == "Anomaly") for row in csv.DictReader(f)}


def bgl_lines(path: Path):
    """(timestamp, message, alert category or None) per line.
    - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO msg
    The first field is "-" for normal lines and the alert category (KERNDTLB, APPREAD...) for alerts."""
    with open(path, errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ", 9)
            if len(parts) < 7:  # a few lines are truncated before the message
                continue
            yield float(parts[1]), " ".join(parts[6:]), None if parts[0] == "-" else parts[0]


def ssh_lines(path: Path, year: int = 2018):
    """(timestamp, message) per line. Dec 10 06:55:46 LabSZ sshd[24200]: message"""
    with open(path, errors="replace") as f:
        for line in f:
            month, day, time, _host, rest = line.rstrip("\n").split(None, 4)
            ts = datetime.strptime(f"{year} {month} {day} {time}", "%Y %b %d %H:%M:%S").timestamp()
            yield ts, rest


def read_lines(path: Path, wanted) -> dict[int, str]:
    """The given line numbers of a big log file, in one pass."""
    wanted = {int(i) for i in wanted}
    out = {}
    with open(path, errors="replace") as f:
        for i, line in enumerate(f):
            if i in wanted:
                out[i] = line.rstrip("\n")
                if len(out) == len(wanted):
                    break
    return out


def strip_bgl_label(line: str) -> str:
    """BGL's first field is the answer (the alert category); a model must never see it."""
    return line.split(" ", 1)[1]
