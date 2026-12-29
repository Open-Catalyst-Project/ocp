# Contributing to fairchem

This page says how to get a change into fairchem. We assume that contributors
use AI tools. A fully autonomous agent can also open a PR, with no person behind
it, and it follows these rules exactly as a person would. The rules adapt the
[PyTorch AI policy](https://github.com/pytorch/pytorch/blob/main/AI_POLICY.md).

## Open a pull request

The [PR template](.github/PULL_REQUEST_TEMPLATE.md) has four sections. The
`pr policy` check reads them, so keep the headings.

### Write a short summary

The Summary section has two lines. `Why:` names the problem and who runs into
it. `How:` names the implementation strategy. Keep the section to 150 words or
fewer. Reviewers read it before they read the diff.

### Link related work

If the PR fixes an issue, write `Fixes #<issue number>` in the Related section.

### Keep each PR to 1000 changed lines or fewer

The limit counts added and deleted lines together. It skips generated files,
notebooks, snapshot test data, and lock files. The full list is
`size_exempt_globs` in `.github/scripts/pr_policy.py`.

Split larger work into a stack. If a change cannot be split, such as a large
data fixture, a maintainer can add the `large-pr-ok` label.

### Stack large changes

A stack is a series of PRs where each one builds on the one below it.

- Keep each PR in the stack to 1000 changed lines or fewer.
- Start each title with its position, such as `[2/3]`.
- Write `Depends on #<PR number>` in the Related section of every PR except the
  bottom one.

Target `main` with every PR in the stack. CI runs only on PRs into `main`, so a
PR based on another PR's branch gets no lint and no tests. Until the PR below
merges, the diff of a PR also shows the changes below it. Open the bottom PR for
review and keep the rest as drafts. Mark the next PR ready after the one below
it merges. The `pr policy` check skips drafts.

### Show evidence for performance changes

A PR that changes speed or memory use gets the `performance` label. If you
cannot add labels, a maintainer adds it. With that label, the Performance
section needs two lines.

- `Ablations:` gives before and after numbers for each independent change in
  the PR. Measure them on the same hardware, and include the command, the GPU,
  and the system sizes. If a PR fuses two kernels and also changes a batch size,
  show each effect on its own.
- `Regression suite:` gives the verdict from the
  [numerical regression suite](docs/core/common_tasks/regression_suite.md) for
  the inference profile that your change affects. The `fast` check takes about
  6 to 8 minutes on one GPU.

  ```bash
  python -m fairchem.core.regression_suite fast PROFILE --run-on local
  ```

If you cannot run them, for example because you have no GPU, start the line
with `Request:` and say what a maintainer should run.

```text
Regression suite: Request: run `fast` on the `nitro` profile on one H100.
```

A maintainer runs the request and posts the result before the PR merges.

### Add the release labels

The `label_checker` check fails until the PR has a version label (`patch`,
`minor`, `major`, or `no-op`) and a type label (`enhancement`, `bug`, `test`,
`deprecation`, `dependencies`, `documentation`, or `refactor`). If you cannot
add labels, a maintainer adds them.

### Say who reviewed the PR

Check exactly one box in the AI assistance section. Check the first box if a
person read the PR and understands its high-level design and its implementation
details. Check the second box if an autonomous agent opened the PR and no person
reviewed it.

### Check your PR before you mark it ready

1. Add tests for code that you added or changed.
2. Update the documentation if you changed an API.
3. Run `pre-commit run --files <changed files>`.
4. Run the tests with
   `pytest packages/fairchem-core/tests -c packages/fairchem-core/pyproject.toml`.
5. Sign the [Contributor License Agreement](#contributor-license-agreement-cla)
   if you have not yet.
6. Read the whole diff and simplify it. Remove code that the change does not
   need. Generated code is often more complex and indirect than it needs to be.

Keep the PR as a draft until it is ready.

### Answer reviewers directly

A reviewer's question asks for the reasoning behind the change. Answer the
question that was asked, with evidence from the code, tests, or measurements. Do not paste long generated text that the reviewer has to
check for you. If a reviewer asks for a change, make it or explain why not.

## Understand the `pr policy` check

The `pr policy` check runs on every PR that is not a draft. It checks four
things:

- The summary has `Why:` and `How:` and is 150 words or fewer.
- The PR has 1000 changed lines or fewer, or has the `large-pr-ok` label.
- A PR with the `performance` label has the `Ablations:` and
  `Regression suite:` lines.
- Exactly one AI assistance box is checked.

Each failure message names the section or label to fix. The check runs again
when you edit the PR description, push a commit, or change a label.
Dependabot PRs and the branches that merge public `main` into internal `main`
are exempt.

The check reads structure only. Reviewers still judge whether the summary is
accurate and the evidence convincing.

## Why a PR gets closed

- The PR breaks the rules on this page. The closing comment names the rule.
  Maintainers can also block an account that keeps opening PRs that break them.
- The PR had no activity for 30 days and got the `stale` label, then 14 more
  days passed. The `dont-close` label prevents this.

## Contributor License Agreement ("CLA")

We need a signed CLA before we can accept your pull request. You sign it once
for all of Meta's open source projects.

A person signs the CLA, for themselves or for their company. An autonomous
agent opens PRs from a GitHub account that a signed CLA covers.

Sign the CLA at <https://code.facebook.com/cla>.

## Issues

We use GitHub issues to track public bugs and feature requests. Describe a bug
with the steps to reproduce it.

Meta has a [bounty program](https://www.facebook.com/whitehat/) for the safe
disclosure of security bugs. Report security bugs through that program, not in
a public issue.

## License

By contributing to fairchem, you agree that your contributions will be licensed
under the LICENSE file in the root directory of this source tree.
