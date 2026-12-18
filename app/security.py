import hmac
import os
from fastapi import Header, HTTPException, status


def verify_internal_key(x_internal_key: str | None = Header(default=None)) -> str:
    """Verify the internal service secret sent via the x-internal-key header."""
    expected_secret = os.getenv("AI_SERVICE_SECRET", "")
    if not expected_secret or not x_internal_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid internal service key",
        )
    if not hmac.compare_digest(x_internal_key, expected_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid internal service key",
        )
    return x_internal_key
