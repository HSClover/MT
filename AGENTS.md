# MT Repository Guidelines

## Portability

- **No Hardcoded Absolute Paths**: Assume anyone may clone and run this repository from any machine or directory. Never hardcode machine-specific absolute paths (e.g., `M:\MT`, `C:\Users\...`); always resolve paths dynamically relative to the project root (`Path(__file__).resolve()`, `%~dp0`, `$PSScriptRoot`) or via CLI arguments / environment variables.
