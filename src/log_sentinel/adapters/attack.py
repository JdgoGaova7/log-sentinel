"""MITRE ATT&CK Enterprise techniques from MITRE's official STIX bundle.

© The MITRE Corporation. This work is reproduced and distributed with the permission of The MITRE Corporation.
"""
import json
from pathlib import Path

import httpx

URL = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"


def download(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", URL, timeout=300, follow_redirects=True) as resp:
        resp.raise_for_status()
        with open(path, "wb") as f:
            f.writelines(resp.iter_bytes(1 << 20))


def techniques(path: Path) -> list[dict]:
    """Current techniques and sub-techniques: id (T1110.001), name, tactics, description."""
    out = []
    for obj in json.loads(path.read_text())["objects"]:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        ref = next((r for r in obj.get("external_references", []) if r.get("source_name") == "mitre-attack"), None)
        if not ref:
            continue
        out.append({"id": ref["external_id"], "name": obj["name"],
                    "tactics": [p["phase_name"] for p in obj.get("kill_chain_phases", [])],
                    "description": obj.get("description", "").split("\n")[0][:700]})
    return sorted(out, key=lambda t: t["id"])
