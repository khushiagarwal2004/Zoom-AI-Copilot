"""
Zoom API Client.

Provides a high-level interface for interacting with Zoom APIs:
  - Get meeting details
  - Get participant information
  - Manage meeting recordings
  - Real-time meeting control via RTMS
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from config import settings
from zoom.auth import ZoomAuth, get_zoom_auth

logger = logging.getLogger(__name__)


class ZoomAPIError(RuntimeError):
    """Structured Zoom API failure for user-visible diagnostics."""

    def __init__(self, message: str, *, status_code: int | None = None, response: Any = None):
        self.status_code = status_code
        self.response = response
        super().__init__(message)


class ZoomClient:
    """
    Zoom API client for meeting management.
    """
    
    BASE_URL = "https://api.zoom.us/v2"
    
    def __init__(
        self,
        auth: ZoomAuth | None = None,
    ) -> None:
        self._auth = auth or get_zoom_auth()
        self._http_client: httpx.AsyncClient | None = None
    
    @property
    def is_configured(self) -> bool:
        """Check if Zoom is properly configured."""
        return self._auth.is_configured
    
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
    
    async def _request(
        self,
        method: str,
        path: str,
        **kwargs,
    ) -> dict[str, Any]:
        """Make an authenticated request to Zoom API."""
        client = await self._get_client()
        headers = await self._auth.get_headers()
        
        url = f"{self.BASE_URL}{path}"
        
        logger.info("Zoom API request starting method=%s path=%s", method, path)
        response = await client.request(method, url, headers=headers, **kwargs)

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail: Any
            try:
                detail = response.json()
            except ValueError:
                detail = response.text[:1000]
            logger.error(
                "Zoom API request failed method=%s path=%s status=%s response=%s",
                method,
                path,
                response.status_code,
                detail,
            )
            raise ZoomAPIError(
                f"Zoom API {method} {path} failed with HTTP {response.status_code}",
                status_code=response.status_code,
                response=detail,
            ) from exc

        logger.info("Zoom API request succeeded method=%s path=%s", method, path)
        if not response.content:
            return {}
        return response.json()
    
    # =========================================================================
    # Meeting Operations
    # =========================================================================
    
    async def get_meeting(self, meeting_id: str) -> dict[str, Any]:
        """
        Get details about a meeting.
        
        Args:
            meeting_id: The meeting ID (numeric ID, not UUID)
        
        Returns:
            Meeting details including topic, start_time, duration, etc.
        """
        return await self._request("GET", f"/meetings/{meeting_id}")
    
    async def get_meeting_by_uuid(
        self,
        meeting_uuid: str,
    ) -> dict[str, Any]:
        """
        Get meeting by UUID.
        
        UUID is used for past meetings while numeric ID is for upcoming/current.
        """
        # UUID needs to be URL-safe base64 encoded for Zoom API
        return await self._request("GET", f"/past_meetings/{meeting_uuid}")
    
    async def list_upcoming_meetings(
        self,
        user_id: str = "me",
    ) -> list[dict[str, Any]]:
        """
        List upcoming meetings for a user.
        
        Args:
            user_id: User ID or email (default: "me" for authenticated user)
        
        Returns:
            List of upcoming meetings
        """
        response = await self._request("GET", f"/users/{user_id}/meetings")
        return response.get("meetings", [])
    
    async def list_past_meetings(
        self,
        user_id: str = "me",
    ) -> list[dict[str, Any]]:
        """
        List past meetings for a user.
        """
        response = await self._request("GET", f"/users/{user_id}/past_meetings")
        return response.get("meetings", [])
    
    # =========================================================================
    # Participant Operations
    # =========================================================================
    
    async def get_meeting_participants(
        self,
        meeting_id: str,
    ) -> list[dict[str, Any]]:
        """
        Get list of participants from a past meeting.
        
        Note: This only works for past meetings, not live ones.
        """
        response = await self._request("GET", f"/past_meetings/{meeting_id}/participants")
        return response.get("participants", [])
    
    async def list_live_participants(
        self,
        meeting_id: str,
    ) -> list[dict[str, Any]]:
        """
        Get list of participants in a live meeting.
        
        Note: Requires meeting:read:admin scope.
        """
        response = await self._request("GET", f"/meetings/{meeting_id}/participants")
        return response.get("participants", [])
    
    async def get_participant_details(
        self,
        meeting_id: str,
        participant_id: str,
    ) -> dict[str, Any]:
        """Get details about a specific participant in a meeting."""
        response = await self._request(
            "GET", 
            f"/meetings/{meeting_id}/participants/{participant_id}"
        )
        return response
    
    async def get_user(self, user_id: str = "me") -> dict[str, Any]:
        """
        Get information about a Zoom user.
        
        Args:
            user_id: User ID or email (default: "me")
        
        Returns:
            User details including email, first_name, last_name, etc.
        """
        return await self._request("GET", f"/users/{user_id}")
    
    # =========================================================================
    # Recording Operations
    # =========================================================================
    
    async def get_meeting_recordings(
        self,
        meeting_id: str,
    ) -> list[dict[str, Any]]:
        """
        Get recordings for a meeting.
        
        Returns:
            List of recording files with download URLs
        """
        response = await self._request("GET", f"/meetings/{meeting_id}/recordings")
        return response.get("recording_files", [])
    
    async def list_user_recordings(
        self,
        user_id: str = "me",
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        List all recordings for a user.
        
        Args:
            user_id: User ID or email
            from_date: Start date (YYYY-MM-DD)
            to_date: End date (YYYY-MM-DD)
        """
        params = {}
        if from_date:
            params["from"] = from_date
        if to_date:
            params["to"] = to_date
        
        response = await self._request("GET", f"/users/{user_id}/recordings", params=params)
        return response.get("meetings", [])
    
    # =========================================================================
    # RTMS Operations
    # =========================================================================
    
    async def get_rtms_token(self, meeting_id: str) -> dict[str, Any]:
        """
        Get RTMS (Real-Time Media Streaming) token for a meeting.
        
        This token is used to connect to Zoom's RTMS servers.
        
        Note: This is a hypothetical endpoint - actual RTMS token
        acquisition may vary based on Zoom's current API.
        """
        # Note: RTMS token acquisition happens via webhooks
        # This is a placeholder for any direct API access
        return {}
    
    async def start_rtms(
        self,
        meeting_id: str,
        callback_url: str,
    ) -> dict[str, Any]:
        """
        Start RTMS streaming for a live meeting.
        
        Args:
            meeting_id: The meeting ID
            callback_url: URL to receive RTMS callbacks
        
        Returns:
            RTMS session details
        """
        # This would be implemented based on Zoom's RTMS API
        # Currently RTMS is initiated through the Zoom App
        return {"status": "started", "meeting_id": meeting_id}
    
    # =========================================================================
    # Meeting Control
    # =========================================================================
    
    async def end_meeting(self, meeting_id: str) -> dict[str, Any]:
        """End a live meeting for all participants.

        Requires the OAuth app/user to have permission to manage the meeting.
        Zoom rejects this call when the app is not authorized for the host or
        lacks the required meeting write/admin scope.
        """
        return await self._request("PUT", f"/meetings/{meeting_id}/status", json={"action": "end"})
    
    # =========================================================================
    # Helper Methods
    # =========================================================================
    
    async def identify_participant_role(
        self,
        meeting_id: str,
        participant_email: str,
        recruiter_emails: list[str],
    ) -> str:
        """
        Identify if a participant is a recruiter or candidate.
        
        Args:
            meeting_id: The meeting ID
            participant_email: Email of the participant to identify
            recruiter_emails: List of known recruiter email addresses
        
        Returns:
            "recruiter" or "candidate"
        """
        if participant_email.lower() in [e.lower() for e in recruiter_emails]:
            return "recruiter"
        return "candidate"


# =========================================================================
# Global instance
# =========================================================================

_zoom_client: ZoomClient | None = None


def get_zoom_client() -> ZoomClient:
    """Get or create the Zoom client."""
    global _zoom_client
    if _zoom_client is None:
        _zoom_client = ZoomClient()
    return _zoom_client
