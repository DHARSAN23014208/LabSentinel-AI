"""Authentication, RBAC, signed bearer tokens, and sliding-window rate limiting."""

from __future__ import annotations

import base64
from collections import defaultdict, deque
from enum import Enum
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Deque, Dict, Optional, Set
from fastapi import HTTPException, Request, status


class Role(str, Enum):
    ADMINISTRATOR = "Administrator"
    RESEARCHER = "Researcher"
    OPERATOR = "Operator"
    VIEWER = "Viewer"


ROLE_PERMISSIONS: Dict[Role, Set[str]] = {
    Role.VIEWER: {"read"},
    Role.OPERATOR: {"read", "robot_control", "sample_write", "experiment_run"},
    Role.RESEARCHER: {"read", "robot_control", "sample_write", "experiment_run", "benchmark_run", "fault_inject", "export"},
    Role.ADMINISTRATOR: {"read", "robot_control", "sample_write", "experiment_run", "benchmark_run", "fault_inject", "export", "admin"},
}

# Ephemeral CSPRNG fallback if LABSENTINEL_SECRET_KEY is not set in environment
_RUNTIME_SECRET = os.environ.get("LABSENTINEL_SECRET_KEY") or secrets.token_hex(32)
_NODE_SHARED_SECRET = os.environ.get("LABSENTINEL_NODE_TOKEN") or "labsentinel-local-node-dev-token"
SESSION_TTL_SECONDS = int(os.environ.get("LABSENTINEL_SESSION_TTL_S", "28800"))  # 8 hours


def hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, dk_hex = stored_hash.split("$", 1)
        expected = hash_password(password, salt_hex=salt_hex).split("$", 1)[1]
        return hmac.compare_digest(expected, dk_hex)
    except Exception:
        return False


def create_signed_token(payload: Dict[str, object]) -> str:
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(_RUNTIME_SECRET.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_signed_token(token: str) -> Optional[Dict[str, object]]:
    try:
        body, sig = token.split(".", 1)
        expected = hmac.new(_RUNTIME_SECRET.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        data = json.loads(base64.urlsafe_b64decode(body.encode("ascii")).decode("utf-8"))
        if float(data.get("exp", 0)) < time.time():
            return None
        return data
    except Exception:
        return None


def verify_node_token(token: Optional[str]) -> bool:
    if not token:
        return False
    return hmac.compare_digest(token, _NODE_SHARED_SECRET)


def has_permission(role: str, permission: str) -> bool:
    try:
        r = Role(role)
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS.get(r, set())


class RateLimiter:
    """In-memory sliding-window rate limiter per client key."""

    def __init__(self, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.time()
        q = self._hits[key]
        while q and (now - q[0]) > self.window_seconds:
            q.popleft()
        if len(q) >= self.max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry shortly.",
            )
        q.append(now)


def extract_bearer_token(request: Request) -> Optional[str]:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None
