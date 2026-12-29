"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

GITHUB_API = "https://api.github.com"


@dataclass(frozen=True)
class Config:
    """
    Every tunable of the PR policy.
    """

    max_lines: int = 1000
    size_exempt_globs: tuple[str, ...] = (
        "docs/llms-full.txt",
        "**/*.ipynb",
        "**/__snapshots__/**",
        "*.lock",
    )
    size_override_label: str = "large-pr-ok"
    performance_label: str = "performance"
    exempt_authors: frozenset[str] = frozenset({"dependabot[bot]"})
    exempt_branch_prefix: str = "sync/public-main-to-"
    summary_max_words: int = 150


CONFIG = Config()


@dataclass(frozen=True)
class ChangedFile:
    """
    One file in a pull request's diff.
    """

    filename: str
    additions: int
    deletions: int


@dataclass(frozen=True)
class PullRequest:
    """
    The parts of a pull request that the policy reads.

    Attributes:
        number: The pull request number.
        author: The author's login.
        body: The raw description.
        labels: The pull request's labels.
        files: Every changed file.
        head_ref: The source branch, or None when it is in another repository,
            such as a fork.
    """

    number: int
    author: str
    body: str
    labels: frozenset[str]
    files: tuple[ChangedFile, ...]
    head_ref: str | None = None


_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
_HEADING = re.compile(r"^##(?!#)[ \t]*(.*?)[ \t]*$", re.MULTILINE)
_PLACEHOLDER = re.compile(r"<[^<>]*>")
_REQUEST = re.compile(r"^request:", re.IGNORECASE)
_CHECKBOX = re.compile(r"^[ \t]*[-*][ \t]+\[([ xX])\](.*)$", re.MULTILINE)
_NEXT_PAGE = re.compile(r'<([^>]+)>;\s*rel="next"')


def _sections(body: str) -> dict[str, str]:
    """
    Maps each lowercased ``## heading`` to its text, with HTML comments removed.
    """
    text = _COMMENT.sub("", body.replace("\r\n", "\n"))
    parts = _HEADING.split(text)
    sections: dict[str, str] = {}
    for heading, content in zip(parts[1::2], parts[2::2]):
        sections.setdefault(heading.lower(), content)
    return sections


def _value(section: str, key: str) -> str:
    match = re.search(
        rf"^[ \t]*{re.escape(key)}[ \t]*:(.*)$", section, re.IGNORECASE | re.MULTILINE
    )
    return match.group(1).strip() if match else ""


def _filled(value: str) -> bool:
    return bool(value) and not _PLACEHOLDER.fullmatch(value)


def _answered(value: str) -> bool:
    return _filled(_REQUEST.sub("", value, count=1).strip())


def _unfilled(
    section: str, keys: tuple[str, ...], filled: Callable[[str], bool] = _filled
) -> str:
    """
    Names the keys whose values are not filled in, such as "`Why:` and `How:`".
    """
    return " and ".join(f"`{key}:`" for key in keys if not filled(_value(section, key)))


def _size_exempt(filename: str, globs: tuple[str, ...]) -> bool:
    # Dropping "**/" lets it also match zero directories, so "**/*.ipynb"
    # covers a notebook at the repository root.
    return any(
        fnmatch.fnmatchcase(filename, glob)
        or fnmatch.fnmatchcase(filename, glob.replace("**/", ""))
        for glob in globs
    )


def _check_summary(pr: PullRequest, config: Config) -> str | None:
    section = _sections(pr.body).get("summary")
    if section is None:
        return (
            "Add a `## Summary` section with a `Why:` line and a `How:` line, "
            "as in the PR template."
        )
    if unfilled := _unfilled(section, ("Why", "How")):
        return (
            f"Fill in {unfilled} under `## Summary`. Write your text on the same "
            "line, in place of the template placeholder."
        )
    words = len(section.split())
    if words > config.summary_max_words:
        return (
            f"`## Summary` has {words} words. Cut it to "
            f"{config.summary_max_words} or fewer and move details further down."
        )
    return None


def _check_size(pr: PullRequest, config: Config) -> str | None:
    if config.size_override_label in pr.labels:
        return None
    total = sum(
        file.additions + file.deletions
        for file in pr.files
        if not _size_exempt(file.filename, config.size_exempt_globs)
    )
    if total <= config.max_lines:
        return None
    return (
        f"This PR changes {total} lines outside exempt files, over the "
        f"{config.max_lines}-line limit. Split it into a stack of smaller PRs, or "
        f"ask a maintainer for the `{config.size_override_label}` label."
    )


def _check_performance(pr: PullRequest, config: Config) -> str | None:
    if config.performance_label not in pr.labels:
        return None
    section = _sections(pr.body).get("performance")
    if section is None:
        return (
            f"A PR with the `{config.performance_label}` label needs a "
            "`## Performance` section with `Ablations:` and `Regression suite:` "
            "lines."
        )
    if unfilled := _unfilled(section, ("Ablations", "Regression suite"), _answered):
        return (
            f"Fill in {unfilled} under `## Performance` with results, or with "
            "`Request:` followed by what a maintainer should run and on which "
            "hardware."
        )
    return None


def _check_ai_assistance(pr: PullRequest, config: Config) -> str | None:
    section = _sections(pr.body).get("ai assistance")
    if section is None:
        return (
            "Add the `## AI assistance` section from the PR template and check "
            "exactly one box."
        )
    checked = [text for mark, text in _CHECKBOX.findall(section) if mark != " "]
    if len(checked) != 1:
        return (
            f"Check exactly one box under `## AI assistance`. {len(checked)} are "
            "checked."
        )
    return None


@dataclass(frozen=True)
class Rule:
    """
    One policy rule. ``check`` returns a message for the PR author, or None.
    """

    name: str
    check: Callable[[PullRequest, Config], str | None]


RULES: tuple[Rule, ...] = (
    Rule("summary", _check_summary),
    Rule("size", _check_size),
    Rule("performance", _check_performance),
    Rule("ai_assistance", _check_ai_assistance),
)


def evaluate(pr: PullRequest, config: Config = CONFIG) -> list[str]:
    """
    Checks a pull request against every rule.

    Args:
        pr: The pull request.
        config: The policy's tunables.

    Returns:
        One ``"<rule>: <message>"`` string per violated rule, empty when the PR
        passes or its author is exempt.
    """
    if pr.author in config.exempt_authors or (
        pr.head_ref is not None and pr.head_ref.startswith(config.exempt_branch_prefix)
    ):
        return []
    return [
        f"{rule.name}: {message}"
        for rule in RULES
        if (message := rule.check(pr, config)) is not None
    ]


def _get(url: str, token: str | None) -> tuple[object, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response), response.headers.get("Link", "")


def _get_all_pages(url: str, token: str | None) -> list[dict]:
    items: list[dict] = []
    next_url: str | None = url
    while next_url:
        page, link = _get(next_url, token)
        items.extend(page)
        match = _NEXT_PAGE.search(link)
        next_url = match.group(1) if match else None
    return items


def load_pull_request(repo: str, number: int, token: str | None) -> PullRequest:
    """
    Fetches a pull request and its changed files.

    Args:
        repo: The repository as OWNER/REPO.
        number: The pull request number.
        token: A GitHub token, or None for unauthenticated requests.

    Returns:
        The pull request.
    """
    pull_url = f"{GITHUB_API}/repos/{repo}/pulls/{number}"
    pull, _ = _get(pull_url, token)
    files = _get_all_pages(f"{pull_url}/files?per_page=100", token)
    return PullRequest(
        number=pull["number"],
        author=pull["user"]["login"],
        body=pull["body"] or "",
        labels=frozenset(label["name"] for label in pull["labels"]),
        files=tuple(
            ChangedFile(file["filename"], file["additions"], file["deletions"])
            for file in files
        ),
        head_ref=(
            pull["head"]["ref"]
            if (pull["head"]["repo"] or {}).get("full_name")
            == pull["base"]["repo"]["full_name"]
            else None
        ),
    )


def _append_step_summary(path: str, repo: str, violations: list[str]) -> None:
    guide = f"https://github.com/{repo}/blob/main/CONTRIBUTING.md#open-a-pull-request"
    lines = [
        "### PR policy",
        "",
        *(f"- {violation}" for violation in violations),
        "",
        f"See the [pull request section of CONTRIBUTING.md]({guide}).",
        "",
    ]
    with open(path, "a", encoding="utf-8") as summary:
        summary.write("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a pull request against the fairchem PR policy."
    )
    parser.add_argument("--repo", required=True, help="OWNER/REPO")
    parser.add_argument("--pr", required=True, type=int, help="pull request number")
    args = parser.parse_args(argv)
    try:
        pr = load_pull_request(args.repo, args.pr, os.environ.get("GITHUB_TOKEN"))
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as error:
        print(f"Could not read PR #{args.pr} from the GitHub API: {error}")
        return 2
    violations = evaluate(pr, CONFIG)
    if not violations:
        print(f"PR #{pr.number} follows the PR policy.")
        return 0
    for violation in violations:
        print(f"- {violation}")
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        _append_step_summary(summary_path, args.repo, violations)
    return 1


if __name__ == "__main__":
    sys.exit(main())
