# Proposed GitHub Actions workflow

`tests.yml` is a CI workflow that runs the pytest suite on PRs and pushes to `main`. It is staged here because the bot's
GitHub token has no `workflow` scope (GitHub refuses pushes touching `.github/workflows/`). To enable it, rename the file to
`.github/workflows/tests.yml` in the GitHub web editor on this branch and delete this folder.
