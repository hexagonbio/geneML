---
name: git-pr-workflow
description: Methodical Git branch and pull-request work in geneML. Use when creating or updating branches, commits, pushes, pull requests, or review requests.
---

# geneML Git and pull-request workflow

Use this skill for Git work that changes a branch or pull request in this repository. It complements the repository's code and test instructions. Follow the user's requested branch, base, and scope; do not turn a local task into a PR workflow without reason.

## Establish repository state

- Confirm the repository and worktree with `pwd`, `git status --short --branch`, and `git worktree list`. Inspect remotes, recent commits, the target base branch, and any existing PR before choosing where to work.
- Read applicable `AGENTS.md` files and the relevant project instructions.
- Preserve existing staged, unstaged, and untracked user work. Do not use `reset --hard`, `clean`, or overwrite files to make the tree convenient. If the requested branch is already checked out elsewhere, use that worktree or create another one rather than disturbing it.
- Work on the user-selected feature branch. Avoid committing task changes directly to `main`. Do not rewrite published branch history or force-push unless the user explicitly asks.

## Make and inspect the change

- Keep changes within the requested scope and follow existing project conventions.
- Before committing, inspect the full diff and staged diff, run `git diff --check`, and ensure unrelated or generated files are not included.
- Run the repository's relevant formatter, linter, targeted tests, and task-specific smoke checks. For PR work, include the checks required by repository CI. Do not claim a check passed unless it completed successfully. Add tests when the task calls for them or when needed to verify the requested behavior.
- Stage only intended paths. Use a clear commit message that describes the change.
- For PRs covering multiple topics, organize commits into self-contained changes by topic. Fold formatting and lint fixes into the commits that introduced the affected changes. Keep standalone lint commits for independently scoped cleanup. For a single-topic PR that will be squash-merged, follow-up commits can stay separate unless a reviewer requests a cleanup.

## Update the branch and pull request

- Refresh the base branch when needed to avoid building on stale code. Integrate it carefully, resolve conflicts, then rerun relevant checks.
- Rebase when needed to organize commits by topic. Use fixup commits and autosquash to fold related changes into earlier commits. After a history-only rewrite, verify that the final diff is unchanged. When the user has authorized rewriting published history, push with `--force-with-lease`.
- Before pushing, verify the current branch, commit list, and branch diff. Push only the intended branch and confirm the remote head matches the commit being discussed.
- Keep the PR title and description accurate for the complete current diff. Update the description when new commits change scope or verification results. Put actual test and CI results in the description; distinguish local checks from GitHub Actions checks.
- Prefer a draft PR when sharing work for feedback before it is ready for formal review.

## CI and human-feedback gates

Formal review requests have two gates: required CI must pass on the latest PR head, and at least one human must have given substantive feedback on the reviewable changes and that feedback must be addressed or explicitly resolved.

1. After each push, inspect the PR head commit and all required checks. Use the GitHub UI or `gh` to view check status and logs. Wait while checks are pending. If a check fails, inspect its log, fix the cause, push the fix, and wait for checks on the new head. A local run does not substitute for remote CI.
2. Once CI is green, share the reviewable PR or diff with the user and invite informal feedback before requesting a formal GitHub review. A human comment or response about the changes counts; bot output and silence do not. Do not message collaborators through email, chat, or other external channels unless the user authorized that contact.
3. Incorporate the human feedback. If it changes the branch, rerun relevant local checks, push the update, and wait for required CI to pass on that latest head. Update the PR description if needed.
4. Request a named formal reviewer only when both gates are satisfied and the user has authorized the review request. If feedback has not arrived, keep the PR in draft or pause and tell the user what is still needed. Do not treat a pending check as passing or request review just because the PR is open.

If GitHub status or logs are inaccessible, say that CI is unverified and do not report the PR as ready for review. If the user explicitly changes the sequence, confirm which gate they want to waive before proceeding with a formal review request.

## Report completion

Summarize the branch and latest commit, link the PR, list the checks and their actual status, and say whether human feedback was received and incorporated. Call out any remaining gate or blocker plainly.
