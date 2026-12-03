# The audit repository

Until 2026-12-03, `audit/` (validation records, receipts, native GENIE
comparison outputs; about 22 GB tracked and 124 GB more ignored on the
development machine) was part of this repository. A clone was then 15 GB or
more. It is now a separate git repository, `diff-xsec-audit`, checked out at
`audit/` inside this checkout and ignored here (`/audit/` in `.gitignore`).
Paths such as `audit/full-port-execution-2026-10-31/...` therefore still
resolve on the development machine, and the older tests and
`scripts/validate_*` that read them still work there.

Nothing in `src/` reads `audit/`. The three records the tune channels used
to read at run time are now package assets; see
`src/diff_xsec/assets/RUNTIME_INPUTS.md`.

## How the split was made

Both histories were rewritten from the same repository state with
`git filter-repo`:

- this repository: `git filter-repo --invert-paths --path audit/`. Commits
  that only touched `audit/` were dropped (386 of 797); every kept commit has
  exactly the original tree without `audit/`, and its author, date and message
  are unchanged.
- `diff-xsec-audit`: `git filter-repo --path audit/ --path-rename audit/:`
  on `main`. Every kept commit has exactly the original `audit/` tree, now at
  the root.

All commit hashes changed. `docs/history-rewrite-2026-12-03-commit-map.txt`
maps each old commit of this repository to its new one (or to zeros if it
was dropped). The audit repository holds its own map in the same place.
Use the map to resolve a diff-xsec commit hash recorded in a validation
summary, document or commit message written before the split. Commit
messages were rewritten by `git filter-repo` where they quoted an
abbreviated hash; files were not.

## Getting the audit repository

On the development machine it is already at `audit/`. Elsewhere, clone it
into `audit/` at the top of a checkout. Only the older heading and
port-campaign tests and scripts need it. Clone it only if you work on those:
it is about 11 GB.

## Rules

- Do not add new material to `audit/`. Small validation summaries go in
  `validation/` in this repository.
- Library code and the tune tests must not read `audit/`.
