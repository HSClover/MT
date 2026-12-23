# MT Repository Guidelines

## Git Workflow & Commit Convention

- **Dedicated Branch (`antigravity`)**: Perform all edits, `git add`, `git commit`, and `git push` operations on the `antigravity` branch only. You may proceed through `add` → `commit` → `push` on `antigravity` without asking each time (once tool execution is approved).
- **Split Commits by Topic**: Do not lump unrelated changes into a single commit. Split commits cleanly by logical topic or feature for easier maintenance.
- **Commit Message Format**: Always start commit messages with a tag and spaces around the colon (`<Tag> : <summary>`):
  - `Add : <추가 내용 요약>`
  - `Modify : <수정 내용 요약>`
  - `Fix : <오류 수정 요약>`
  - `Del : <삭제 내용 요약>`
- **`main` Branch Protection**: Never merge into `main`, push directly to `main`, or open/merge a PR to `main` proactively. Only do so after the user explicitly verifies the build/runtime and asks to merge or create a PR.
- **Exclude Local IDE Caches**: Do not commit local IDE cache files such as `android_app/.idea/caches/deviceStreaming.xml`.
