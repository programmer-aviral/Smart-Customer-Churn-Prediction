# Config

This folder is reserved for configuration files and environment-specific
settings as the project grows (for example: per-environment YAML/JSON
config files, logging configuration, or deployment configuration for
Phase 7).

Currently, most runtime configuration lives in:

- `src/config.py` — paths, constants, and ML settings
- `.env` (copied from `.env.example`) — environment variables such as
  `APP_ENV`, `MODEL_PATH`, and `LOG_LEVEL`

As Phase 6 (FastAPI) and Phase 7 (Docker/Deployment) are implemented,
environment-specific files (e.g. `config/development.yaml`,
`config/production.yaml`) can be added here without changing the rest
of the codebase.
