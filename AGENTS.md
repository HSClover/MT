# MT Repository Guidelines

## Git Workflow & Commit Convention

- **Dedicated Branch (`antigravity`)**: Perform all edits, `git add`, `git commit`, and `git push` operations on the `antigravity` branch only. You may proceed through `add` → `commit` → `push` on `antigravity` without asking each time (once tool execution is approved).
- **Split Commits by Topic**: Do not lump unrelated changes into a single commit. Split commits cleanly by logical topic or feature for easier maintenance.
- **Commit Message Format**: Always start commit messages with a tag and spaces around the colon (`<Tag> : <summary>`):
  - `Add : <추가 내용 요약>`
  - `Modify : <수정 내용 요약>`
  - `Fix : <오류 수정 요약>`
  - `Del : <삭제 내용 요약>`
- **`main` Branch Protection & PR Merge**: Never push directly to `main`, and never open or merge a PR to `main` proactively. Only do so when the user explicitly requests a PR (which indicates they have already verified there are no errors). When requested, create the PR, **merge it into `main`**, **sync local `main` with `origin/main`** (e.g., `git fetch origin main:main`), and **always keep the `antigravity` branch** (do not delete it).
- **Exclude Local IDE Caches**: Do not commit local IDE cache files such as `android_app/.idea/caches/deviceStreaming.xml`.

## Code Execution & Long-Running Jobs

- **Short Checks & Tests (Run Directly)**: Execute quick verification commands, unit tests, syntax checks, smoke tests, and progress/status checks directly within Antigravity to validate changes and move work forward.
- **Long-Running Jobs (Provide Shell Command Only)**: Do **not** run long-running workloads (such as full dataset extraction, large archive batch processing, or full model training) inside Antigravity's internal shell or background tasks. Instead, provide the ready-to-run command (using the project's `venv` when applicable) so the user can execute it in a separate external terminal without consuming agent tokens.
