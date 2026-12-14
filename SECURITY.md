# Security Policy

## Supported Versions

Security updates are applied to the latest release on the `main` branch.

| Version | Supported |
| :--- | :--- |
| `1.x` (`main`) | Yes |
| `< 1.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through [GitHub Security Advisories](https://github.com/smit45-m/multi-agent-research-assistant/security/advisories/new) with:

- A clear description of the vulnerability and affected files or endpoints.
- Minimal reproduction steps or a proof-of-concept payload.
- Potential impact (e.g., cross-tenant data access, PII leakage, prompt injection bypass, auth bypass).

You can expect an initial acknowledgement within **72 hours** and a remediation timeline once the issue is confirmed.

## Security Architecture & Known Scope

Scholar-Agent implements defense-in-depth controls for multi-tenant and privacy-sensitive research workflows:

- **Per-Tenant Isolation**: Authenticated users receive isolated MongoDB databases (`scholar_u_*`) and isolated FAISS vector stores (`app/db/user_repository.py`).
- **Authentication & Rate Limiting**: Salted `bcrypt` password hashing, account lockout protection, stateful `jti`-tracked JWT revocation (`app/auth/security.py`), IP rate limiting (`60 req/min`), and optional `X-API-Key` enforcement (`app/api/middleware.py`).
- **Air-Gapped Privacy Mode**: Thread-scoped `air_gapped_scope()` (`app/rag/privacy_guard.py`) blocks outbound cloud LLM and web search calls when `privacy_mode=True`.
- **Untrusted Input Sanitization**: `sanitize_untrusted_text()` strips common prompt-injection delimiters and `redact_pii()` masks emails, phone numbers, SSNs, card numbers, and secrets.

### Active Hardening Priorities

- Hardening live LLM output-side PII filtering under adversarial prompts (tracked from the live DeepEval adversarial PII probe).
- Expanding automated static and dependency security scanning in CI.
