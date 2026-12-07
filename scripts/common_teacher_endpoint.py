"""Resolve the teacher URL and share its HTTP client across probes and collection."""
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values


def teacher_endpoint(env_file, fallback):
    path = Path(env_file)
    if not path.exists():
        return fallback
    values = dotenv_values(path)
    name = "GLM_BASE_URL" if "GLM_BASE_URL" in values else "URL" if "URL" in values else None
    if name is None:
        return fallback
    base = values.get(name)
    if not base:
        raise ValueError(f"{name} is empty")
    base = base.rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f"{name} must be an HTTPS URL without credentials, query or fragment")
    if parsed.path.endswith("/chat/completions"):
        return base
    return base + ("/chat/completions" if parsed.path.endswith("/v1") else "/v1/chat/completions")


def teacher_client(key, timeout):
    import httpx

    return httpx.Client(http2=True, timeout=timeout, trust_env=True,
                        headers={"Authorization": "Bearer " + key,
                                 "Content-Type": "application/json",
                                 "Accept": "application/json"})
