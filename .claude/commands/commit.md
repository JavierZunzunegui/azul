---
allowed-tools: Bash(git add:*), Bash(git status:*), Bash(git commit:*), Bash(git log:*), Bash(git diff:*)
description: Create a git commit
---

## Context

- Current git status: !`git status`
- Current git diff (staged and unstaged changes): !`git diff HEAD`
- Recent commits: !`git log -n 5`

## Your task

Create a single git commit. Provide a detailed, multi-line description.

Add this at the end of the commit messages:

```
Co-authored-by: Claude <noreply@anthropic.com>
```