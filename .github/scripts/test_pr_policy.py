"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from pr_policy import ChangedFile, PullRequest, evaluate

# The workflow runs these with stdlib unittest on a bare runner, without pytest.
# ruff: noqa: PT009

TEMPLATE = Path(__file__).resolve().parents[1] / "PULL_REQUEST_TEMPLATE.md"

WHY = "Why: Batch MD recomputes the neighbor list every frame, which slows runs."
HOW = "How: Cache the neighbor list and rebuild it only when an atom moves far."
PERSON_BOX = "- [x] A person read and understands the high level and implementation level details."
AGENT_BOX = "- [ ] An autonomous agent opened this PR. No person reviewed it."

VALID_BODY = f"""\
<!--
Read CONTRIBUTING.md before you open this PR.
-->

## Summary

{WHY}
{HOW}

## AI assistance

<!-- Check exactly one box. -->

{PERSON_BOX}
{AGENT_BOX}
"""

PERFORMANCE_SECTION = """
## Performance

Ablations: {ablations}
Regression suite: {suite}
"""


def make_pr(
    body: str = VALID_BODY,
    *,
    author: str = "octocat",
    labels: tuple[str, ...] = (),
    files: tuple[tuple[str, int, int], ...] = (("src/fairchem/core/x.py", 40, 10),),
    head_ref: str | None = None,
) -> PullRequest:
    return PullRequest(
        number=1,
        author=author,
        body=body,
        labels=frozenset(labels),
        files=tuple(ChangedFile(*file) for file in files),
        head_ref=head_ref,
    )


def violated(pr: PullRequest) -> list[str]:
    return [violation.split(":", 1)[0] for violation in evaluate(pr)]


def message(pr: PullRequest, rule: str) -> str:
    return next(v for v in evaluate(pr) if v.startswith(f"{rule}:"))


class BodyTest(unittest.TestCase):
    def test_valid_body_passes(self):
        self.assertEqual(evaluate(make_pr()), [])

    def test_valid_body_with_windows_line_endings_passes(self):
        self.assertEqual(evaluate(make_pr(VALID_BODY.replace("\n", "\r\n"))), [])

    def test_headings_match_case_insensitively(self):
        body = VALID_BODY.replace("## Summary", "## SUMMARY").replace(
            "## AI assistance", "## ai Assistance"
        )
        self.assertEqual(evaluate(make_pr(body)), [])

    def test_untouched_template_fails_every_rule_it_can(self):
        pr = make_pr(TEMPLATE.read_text(), labels=("performance",))
        self.assertEqual(violated(pr), ["summary", "performance", "ai_assistance"])


class SummaryTest(unittest.TestCase):
    def test_placeholder_why_fails(self):
        body = VALID_BODY.replace(WHY, "Why: <the problem this PR solves>")
        self.assertEqual(violated(make_pr(body)), ["summary"])

    def test_missing_how_fails(self):
        self.assertEqual(violated(make_pr(VALID_BODY.replace(HOW, ""))), ["summary"])

    def test_missing_section_fails(self):
        body = VALID_BODY.replace("## Summary", "## Overview")
        self.assertEqual(violated(make_pr(body)), ["summary"])

    def test_over_length_summary_fails(self):
        body = VALID_BODY.replace(HOW, f"{HOW} {'word ' * 150}")
        self.assertEqual(violated(make_pr(body)), ["summary"])

    def test_word_limit_is_inclusive(self):
        base = len(f"{WHY} {HOW}".split())
        for extra, rules in ((150 - base, []), (151 - base, ["summary"])):
            with self.subTest(words=base + extra):
                body = VALID_BODY.replace(HOW, f"{HOW} {'word ' * extra}")
                self.assertEqual(violated(make_pr(body)), rules)

    def test_words_inside_comments_do_not_count(self):
        body = VALID_BODY.replace(HOW, f"{HOW}\n<!-- {'word ' * 200} -->")
        self.assertEqual(evaluate(make_pr(body)), [])


class SizeTest(unittest.TestCase):
    def test_over_limit_fails_and_states_total_and_limit(self):
        pr = make_pr(files=(("src/a.py", 600, 300), ("tests/test_a.py", 100, 1)))
        self.assertEqual(violated(pr), ["size"])
        self.assertIn("1001", message(pr, "size"))
        self.assertIn("1000", message(pr, "size"))

    def test_at_limit_passes(self):
        pr = make_pr(files=(("src/a.py", 600, 300), ("tests/test_a.py", 100, 0)))
        self.assertEqual(evaluate(pr), [])

    def test_exempt_files_are_not_counted(self):
        for path in (
            "docs/llms-full.txt",
            "demo.ipynb",
            "docs/core/tutorial.ipynb",
            "packages/fairchem-core/tests/models/__snapshots__/test_uma.ambr",
            "uv.lock",
            "packages/fairchem-core/poetry.lock",
        ):
            with self.subTest(path=path):
                pr = make_pr(files=((path, 5000, 0), ("src/a.py", 10, 0)))
                self.assertEqual(evaluate(pr), [])

    def test_similar_but_unexempt_file_is_counted(self):
        pr = make_pr(files=(("docs/core/llms.txt", 5000, 0),))
        self.assertEqual(violated(pr), ["size"])

    def test_override_label_passes(self):
        pr = make_pr(labels=("large-pr-ok",), files=(("src/a.py", 5000, 0),))
        self.assertEqual(evaluate(pr), [])


class PerformanceTest(unittest.TestCase):
    def performance_pr(self, ablations: str, suite: str) -> PullRequest:
        section = PERFORMANCE_SECTION.format(ablations=ablations, suite=suite)
        return make_pr(VALID_BODY + section, labels=("performance",))

    def test_request_with_text_passes(self):
        pr = self.performance_pr(
            "Request: run fast nitro on H100", "Request: run fast nitro on H100"
        )
        self.assertEqual(evaluate(pr), [])

    def test_results_pass(self):
        pr = self.performance_pr("1.8x at 1000 atoms on one H100", "PASS")
        self.assertEqual(evaluate(pr), [])

    def test_placeholder_fails(self):
        pr = self.performance_pr("1.8x at 1000 atoms", "<verdict from the suite>")
        self.assertEqual(violated(pr), ["performance"])

    def test_bare_request_fails(self):
        pr = self.performance_pr("Request:", "PASS")
        self.assertEqual(violated(pr), ["performance"])

    def test_request_with_placeholder_fails(self):
        pr = self.performance_pr("Request: <what to run>", "PASS")
        self.assertEqual(violated(pr), ["performance"])

    def test_missing_section_message_names_the_section(self):
        pr = make_pr(labels=("performance",))
        self.assertIn("`## Performance` section", message(pr, "performance"))

    def test_missing_section_fails_only_with_label(self):
        self.assertEqual(violated(make_pr(labels=("performance",))), ["performance"])
        self.assertEqual(evaluate(make_pr()), [])


NONE_CHECKED = VALID_BODY.replace(PERSON_BOX, PERSON_BOX.replace("[x]", "[ ]"))


def agent_body() -> str:
    return NONE_CHECKED.replace(AGENT_BOX, AGENT_BOX.replace("- [ ]", "- [x]"))


class AiAssistanceTest(unittest.TestCase):
    def test_zero_or_two_boxes_fail(self):
        two_checked = VALID_BODY.replace(AGENT_BOX, AGENT_BOX.replace("- [ ]", "- [X]"))
        for body in (NONE_CHECKED, two_checked):
            with self.subTest(body=body):
                self.assertEqual(violated(make_pr(body)), ["ai_assistance"])

    def test_agent_box_alone_passes(self):
        self.assertEqual(evaluate(make_pr(agent_body())), [])

    def test_template_agent_box_passes_when_checked(self):
        template = TEMPLATE.read_text()
        checked = template.replace(AGENT_BOX, AGENT_BOX.replace("- [ ]", "- [x]"))
        self.assertNotEqual(checked, template)
        pr = make_pr(checked)
        self.assertNotIn("ai_assistance", violated(pr))


class ExemptionTest(unittest.TestCase):
    def test_dependabot_is_exempt(self):
        pr = make_pr(
            "Bumps torch from 2.12 to 2.13.",
            author="dependabot[bot]",
            files=(("packages/fairchem-core/pyproject.toml", 3000, 3000),),
        )
        self.assertEqual(evaluate(pr), [])

    def test_public_main_sync_branch_is_exempt(self):
        pr = make_pr(
            "Merge public main into internal main.",
            files=(("src/fairchem/core/x.py", 5000, 5000),),
            head_ref="sync/public-main-to-main-1d408a1138dd",
        )
        self.assertEqual(evaluate(pr), [])

    def test_sync_branch_name_from_a_fork_is_not_exempt(self):
        pr = make_pr("Merge public main into internal main.", head_ref=None)
        self.assertEqual(violated(pr), ["summary", "ai_assistance"])


if __name__ == "__main__":
    unittest.main()
