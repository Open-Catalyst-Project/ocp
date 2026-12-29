<!--
Read CONTRIBUTING.md before you open this PR. The `pr policy` check reads the
headings below, so keep them. Replace each <...> placeholder, and keep each
answer on the same line as its key, such as "Why:". HTML comments are ignored.
-->

## Summary

Why: <the problem this PR solves and who runs into it, in one or two sentences>
How: <the implementation strategy, in one to three sentences>

## Related

<!--
Optional. Link a related issue with "Fixes #<issue number>". In a stack, write
"Depends on #<PR number>" in every PR except the bottom one. Delete this
section if it is empty.
-->

## Performance

<!--
Required when the PR has the `performance` label. Delete this section otherwise.
Each line takes either results or a line that starts with "Request:" and says
what a maintainer should run, on which hardware.
-->

Ablations: <before and after numbers for each independent change, with the command and hardware>
Regression suite: <verdict from `python -m fairchem.core.regression_suite fast PROFILE --run-on local`>

## AI assistance

<!-- Check exactly one box. -->

- [ ] A person read and understands the high level and implementation level details.
- [ ] An autonomous agent opened this PR. No person reviewed it.
