# config/

This directory is reserved for environment-specific configuration files.

## What Goes Here

| File                  | Purpose                                          |
|-----------------------|--------------------------------------------------|
| `model_config.yaml`   | Model hyperparameter defaults                    |
| `logging.yaml`        | Logging configuration                            |
| `api_config.yaml`     | API server settings (host, port, CORS, etc.)     |

## Environment Variables

Environment variables (secrets, paths, feature flags) are managed via `.env`.
See `.env.example` at the project root for available variables.

## Do Not Commit

- `.env` files with real credentials
- API keys, database connection strings, or any sensitive data

Use `.env.example` as the template and document new variables there.
