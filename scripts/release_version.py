"""Parse container release tags and normalize them to Python project versions."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass


_STABLE_TAG = re.compile(r"^v(?P<base>\d+\.\d+\.\d+)$")
_RC_TAG = re.compile(r"^v(?P<base>\d+\.\d+\.\d+)-rc\.(?P<number>\d+)$")
_DEV_TAG = re.compile(
    r"^v(?P<base>\d+\.\d+\.\d+)-dev(?:\.(?P<number>\d+))?$"
)


@dataclass(frozen=True)
class ReleaseVersion:
    tag_version: str
    project_version: str
    channel: str


PRODUCT_CLAIM_CHANNELS = frozenset({"stable", "rc"})


def parse_release_tag(tag: str) -> ReleaseVersion:
    """Return the container tag version and its PEP 440 project equivalent."""
    if match := _STABLE_TAG.fullmatch(tag):
        base = match.group("base")
        return ReleaseVersion(tag_version=base, project_version=base, channel="stable")

    if match := _RC_TAG.fullmatch(tag):
        base = match.group("base")
        number = match.group("number")
        return ReleaseVersion(
            tag_version=f"{base}-rc.{number}",
            project_version=f"{base}rc{number}",
            channel="rc",
        )

    if match := _DEV_TAG.fullmatch(tag):
        base = match.group("base")
        number = match.group("number") or "0"
        tag_version = f"{base}-dev"
        if match.group("number") is not None:
            tag_version = f"{tag_version}.{number}"
        return ReleaseVersion(
            tag_version=tag_version,
            project_version=f"{base}.dev{number}",
            channel="dev",
        )

    raise ValueError(
        f"Unsupported release tag: {tag}. Expected vX.Y.Z, vX.Y.Z-rc.N, "
        "vX.Y.Z-dev, or vX.Y.Z-dev.N"
    )


def requires_product_claim_gates(tag: str | None) -> bool:
    if not tag:
        return True
    return parse_release_tag(tag).channel in PRODUCT_CLAIM_CHANNELS


def accepted_project_versions(tag: str) -> frozenset[str]:
    """Return pyproject versions that may ship under this container tag.

    Stable tags are cut from main, which keeps the matching ``X.Y.Z.dev0``
    development version until the next release line starts.
    """
    release = parse_release_tag(tag)
    accepted = {release.project_version}
    if release.channel == "stable":
        accepted.add(f"{release.project_version}.dev0")
    return frozenset(accepted)


def require_matching_project_version(tag: str, project_version: str) -> None:
    """Raise ValueError unless pyproject.toml may ship under this tag."""
    accepted = accepted_project_versions(tag)
    if project_version not in accepted:
        expected = " or ".join(sorted(accepted))
        raise ValueError(
            f"pyproject.toml version {project_version!r} does not match {tag}; "
            f"expected {expected}"
        )


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 4) or (len(argv) == 4 and argv[1] != "--project-version"):
        print(
            f"Usage: {argv[0]} <release-tag>\n"
            f"       {argv[0]} --project-version <version> <release-tag>",
            file=sys.stderr,
        )
        return 2
    try:
        if len(argv) == 4:
            require_matching_project_version(argv[3], argv[2])
            return 0
        release = parse_release_tag(argv[1])
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"version={release.tag_version}")
    print(f"project_version={release.project_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
