# Contributing

## Environment

| Item   | Version |
| ------ | ------- |
| Python | 3.11    |
| uv     | latest  |

```sh
uv sync
uv run pre-commit install
```

Development happens on a laptop; the lab server clones the repository and runs it against the local GPU. Keep anything machine-specific (model names, endpoints, paths, tokens) in environment variables, never in the code.

## Formatters

Python is formatted with `isort` and `black`; Markdown, JSON and CSS with `prettier`. Enabling format-on-save in your editor (e.g. `conform.nvim`) is recommended.

Run all hooks manually:

```sh
uv run pre-commit run --all-files
```

Refresh hook versions:

```sh
uv run pre-commit autoupdate
```

## Commit Workflow

`pre-commit` runs on every `git commit`. If a hook fails, it usually fixes the files itself; `git add` them and commit again. Do not use `--no-verify`; CI runs the same hooks and will reject the change.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `refactor:`, `docs:`, ...).

## Pull Requests

- Fill in the checklist in `.github/pull_request_template.md`.
- Make sure CI passes before requesting a review.
- Update `README.md` / `docs/design.md` when behaviour or architecture changes.
