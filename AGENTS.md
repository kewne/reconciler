# Agent Instructions

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/) for all commit messages:

```text
<type>[optional scope]: <description>
```

- Common types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `build`, `ci`, `perf`, `style`, `revert`.
- Use imperative mood, lowercase, and no trailing period (e.g., `fix(pdf_extractor): handle missing date`).
- Mark breaking changes with `!` after the type/scope (e.g., `feat!: ...`) or a `BREAKING CHANGE:` footer.

## Git Worktrees

Create all git worktrees inside the `.worktrees/` directory (e.g., `.worktrees/<name>`).
