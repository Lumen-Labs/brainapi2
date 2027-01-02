"""Selective release for a grounded draft, with a metered model callback."""

from dataclasses import dataclass, field

from . import policy

LIMIT = 120_000
RESERVE = 35_000


def needs_review(scan):
    """Warnings remain in the audit. Only a concrete error buys a model call."""
    for issue in scan["issues"]:
        if issue["severity"] not in ("warning", "error"):
            raise ValueError("Unrecognized severity")
    return any(issue["severity"] == "error" for issue in scan["issues"])


@dataclass
class Budget:
    """Admission control, not a provider-side generation cap.

    A call reports all input (including cached reads) plus output on completion.
    If it overran, its cost is still charged and its answer cannot be released.
    """

    draft: int
    limit: int = LIMIT
    charges: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.limit, self.draft)):
            raise ValueError("Expected nonnegative integer counts")

    @property
    def spent(self):
        return self.draft + sum(self.charges.values())

    def admit(self):
        return self.limit - self.spent >= RESERVE and len(self.charges) < 3

    def charge(self, stage, amount):
        if stage in self.charges or type(amount) is not int or amount <= 0:
            raise ValueError("Duplicate or unmetered stage")
        self.charges[stage] = amount

    def snapshot(self):
        return {
            "limit": self.limit,
            "draft": self.draft,
            "reserve": RESERVE,
            "spent": self.spent,
            "overrun": self.spent > self.limit,
            "charges": dict(self.charges),
        }


def assess(
    domain,
    request,
    material,
    draft,
    folder,
    invoke,
    *,
    draft_tokens=0,
    limit=LIMIT,
    replay=False,
    general=False,
    reuse_before=False,
):
    """Return (released artifact, audit). invoke returns (JSON value, gross tokens).

    Pass a fresh directory per job. replay and reuse_before are exclusively for
    trusted benchmark archives. The general control reviews every draft.
    """
    budget = Budget(draft_tokens, limit)

    def metered(stage, prompt, images):
        answer, amount = invoke(stage, prompt, images)
        budget.charge(stage, amount)
        return answer

    released, trace = policy.assess(
        domain,
        request,
        material,
        draft,
        folder,
        metered,
        replay=replay,
        gate=None if general else needs_review,
        budget=budget,
        general=general,
        reuse_before=reuse_before,
    )
    trace["budget"] = budget.snapshot()
    trace["version"] = "general-editor" if general else "9.0.0-pilot"
    return released, trace
