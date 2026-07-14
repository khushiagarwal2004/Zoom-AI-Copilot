"""
Zoom Authentication Module.

Implements Server-to-Server OAuth for Zoom API access.
This is the recommended authentication method for backend services.

Setup:
    1. Go to https://developers.zoom.us/
    2. Create a Server-to-Server OAuth app
    3. Copy Account ID, Client ID, and Client Secret
    4. Add scopes: meeting:read, meeting:write, recording:read
"""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class ZoomToken:
    """Zoom OAuth token."""
    access_token: str
    token_type: str = "Bearer"
    expires_in: int = 3600
    scope: str = ""
    created_at: float = 0.0
    
    def __post_init__(self):
        if self.created_at == 0.0:
            self.created_at = time.time()
    
    @property
    def is_expired(self) -> bool:
        """Check if token is expired (with 60s buffer)."""
        return time.time() > (self.created_at + self.expires_in - 60)
    
    @property
    def authorization_header(self) -> str:
        """Get Authorization header value."""
        return f"{self.token_type} {self.access_token}"


class ZoomAuth:
    """
    Zoom Server-to-Server OAuth authentication.
    
    This handles obtaining and refreshing access tokens for Zoom API.
    """
    
    TOKEN_URL = "https://zoom.us/oauth/token"
    
    def __init__(
        self,
        account_id: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
    ) -> None:
        self.account_id = account_id or settings.zoom_account_id
        self.client_id = client_id or settings.zoom_client_id
        self.client_secret = client_secret or settings.zoom_client_secret
        self._token: ZoomToken | None = None
        self._http_client: httpx.AsyncClient | None = None
    
    @property
    def is_configured(self) -> bool:
        """Check if Zoom credentials are configured."""
        return bool(self.account_id and self.client_id and self.client_secret)
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=30.0)
        return self._http_client
    
    async def close(self) -> None:
        """Close HTTP client."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
    
    def _encode_credentials(self) -> str:
        """Encode client credentials for Basic auth."""
        credentials = f"{self.client_id}:{self.client_secret}"
        return base64.b64encode(credentials.encode()).decode()
    
    async def get_token(self, force_refresh: bool = False) -> ZoomToken:
        """
        Get a valid Zoom access token.
        
        Will refresh the token if expired or force_refresh is True.
        """
        if not self.is_configured:
            raise ValueError("Zoom credentials not configured")
        
        if self._token and not self._token.is_expired and not force_refresh:
            return self._token
        
        logger.info("Requesting new Zoom access token")
        
        client = await self._get_client()
        
        response = await client.post(
            self.TOKEN_URL,
            params={
                "grant_type": "account_credentials",
                "account_id": self.account_id,
            },
            headers={
                "Authorization": f"Basic {self._encode_credentials()}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        
        response.raise_for_status()
        data = response.json()
        
        self._token = ZoomToken(
            access_token=data["access_token"],
            token_type=data.get("token_type", "Bearer"),
            expires_in=data.get("expires_in", 3600),
            scope=data.get("scope", ""),
        )
        
        logger.info(f"Obtained Zoom token, expires in {self._token.expires_in}s")
        return self._token
    
    async def get_headers(self) -> dict[str, str]:
        """Get authorization headers for Zoom API requests."""
        token = await self.get_token()
        return {
            "Authorization": token.authorization_header,
            "Content-Type": "application/json",
        }


# Global auth instance
_zoom_auth: ZoomAuth | None = None


def get_zoom_auth() -> ZoomAuth:
    """Get or create the Zoom auth instance."""
    global _zoom_auth
    if _zoom_auth is None:
        _zoom_auth = ZoomAuth()
    return _zoom_auth