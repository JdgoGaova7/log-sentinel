"""What the triage agent may do: propose, never act. Plus the ground truth used to grade it."""
from dataclasses import dataclass, field

COMPONENTS = ["kernel", "application", "network", "hardware monitoring", "authentication", "other"]
VERDICTS = ["operational failure", "security incident", "benign"]


@dataclass
class Action:
    description: str
    command: str = ""
    status: str = "pending"  # pending -> approved | rejected, only by a person

    def decide(self, approved: bool, by: str):
        if self.status != "pending":
            raise ValueError(f"action already {self.status}")
        if not by:
            raise ValueError("a decision needs the name of the person who made it")
        self.status = "approved" if approved else "rejected"
        self.decided_by = by


@dataclass
class Report:
    summary: str
    verdict: str
    component: str
    techniques: list[str] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)

    def pending(self) -> list[Action]:
        return [a for a in self.actions if a.status == "pending"]


def bgl_component(category: str) -> str:
    """BGL alert categories start with the subsystem that raised them (Oliner & Stearley, 2007)."""
    for prefix, component in (("KERN", "kernel"), ("APP", "application"), ("LINK", "network"),
                              ("MON", "hardware monitoring"), ("MAS", "hardware monitoring"), ("MMCS", "hardware monitoring")):
        if category.startswith(prefix):
            return component
    return "other"


def technique_matches(predicted: list[str], expected: str) -> bool:
    """T1110.001 counts as T1110: the sub-technique is a finer answer, not a different one."""
    return any(p == expected or p.startswith(expected + ".") for p in predicted)
