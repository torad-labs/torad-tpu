# Security Policy

## Reporting a Vulnerability

`torad-tpu-serve` is a network-facing HTTP server that handles API keys and optional remote image/PDF fetches. Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report vulnerabilities privately via GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Report a vulnerability" on `torad-labs/torad-tpu`).

Please include:
- Affected commit SHA or `torad-tpu-serve` release tag / SHA-256
- Minimal reproduction steps or proof-of-concept request
- Impact assessment (e.g., SSRF, auth bypass, DoS, memory disclosure)

We will acknowledge reports within 3 business days and coordinate a fix and disclosure timeline with you.

## Deployment Hardening Notes

- By default `torad-tpu-serve` binds to `127.0.0.1:8090`. When exposing externally (`--host 0.0.0.0`), always set `--api-key` (`TORAD_TPU_API_KEY`) and place the server behind TLS/reverse proxy or a private VPN/tunnel.
- Never commit credentials, service-account keys, or private bucket tokens to the repository.
