"""The nine guarded policy configurations evaluated in Phase 1."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    name: str
    fixed_fraction: float | None
    payload: str | None


POLICIES = {p.name:p for p in (
    *(Policy(f"Fixed-{value}-KAHO",value/100,"light") for value in (20,25,30)),
    Policy("Dynamic-NoKT",None,None),
    Policy("Dynamic-FullModel",None,"full"),
    Policy("Dynamic-KAHO",None,"light"),
    *(Policy(f"Fixed-{value}-NoKT",value/100,None) for value in (20,25,30)),
)}
DYNAMIC = ("Dynamic-NoKT","Dynamic-FullModel","Dynamic-KAHO")
