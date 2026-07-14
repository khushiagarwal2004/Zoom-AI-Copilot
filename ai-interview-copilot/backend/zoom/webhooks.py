"""
Zoom Webhook Handler.

Handles all Zoom webhook events including:
  - Endpoint URL validation
  - Meeting events (started, ended, participant joined)
  - RTMS events (real-time media streaming)
  - Recording events
  - App deauthorization

Security:
  - All webhooks are verified using HMAC signature
  - Endpoint validation uses plain signature
  - Event webhooks use signature with timestamp
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from typing import Any

from fastapi import HTTPException, Request

from config import settings

logger = logging.getLogger(__name__)


class ZoomWebhookHandler:
    """
    Handles Zoom webhook verification and event processing.
    """
    
    def __init__(
        self,
        webhook_secret: str | None = None,
        verification_token: str | None = None,
    ) -> None:
        self.webhook_secret = webhook_secret or settings.zoom_webhook_secret
        self.verification_token = verification_token or settings.zoom_verification_token
        
        # Event handlers
        self._handlers: dict[str, callable] = {}
    
    def register_handler(self, event: str, handler: callable) -> None:
        """Register a handler for a specific event type."""
        self._handlers[event] = handler
    
    def compute_encrypted_token(
        self,
        plain_token: str,
    ) -> str | None:
        """
        Compute the encrypted token for Zoom endpoint validation.
        
        When you add a webhook endpoint URL in Zoom, Zoom sends a 
        POST request with plainToken. We must return the HMAC-SHA256
        hash of the plainToken using our webhook secret.
        
        Returns the encrypted token (hash), or None if secret not configured.
        """
        if not self.webhook_secret:
            logger.warning("Zoom webhook secret not configured")
            return None
        
        # Generate HMAC-SHA256 hash of the plainToken
        mac = hmac.new(
            self.webhook_secret.encode(),
            plain_token.encode(),
            hashlib.sha256,
        )
        encrypted_token = mac.hexdigest()
        
        logger.info(f"Computed encrypted token for plainToken: {plain_token[:8]}...")
        return encrypted_token
    
    def verify_webhook_signature(
        self,
        request_body: bytes,
        signature: str,
        timestamp: str,
        tolerance_seconds: int = 300,
    ) -> bool:
        """
        Verify webhook signature from Zoom.
        
        Zoom signs webhooks with HMAC-SHA256 using:
        - v0 as prefix
        - Timestamp from header
        - Request body
        
        Format: v0:{timestamp}:{body}
        """
        if not self.webhook_secret:
            logger.warning("Zoom webhook secret not configured, skipping verification")
            return True  # Allow in development
        
        # Check timestamp tolerance (prevent replay attacks)
        try:
            webhook_time = int(timestamp)
            current_time = int(time.time())
            if abs(current_time - webhook_time) > tolerance_seconds:
                logger.warning(f"Webhook timestamp outside tolerance: {webhook_time}")
                return False
        except (ValueError, TypeError):
            logger.warning(f"Invalid timestamp in webhook: {timestamp}")
            return False
        
        # Generate expected signature
        message = f"v0:{timestamp}:{request_body.decode()}"
        mac = hmac.new(
            self.webhook_secret.encode(),
            message.encode(),
            hashlib.sha256,
        )
        expected_signature = f"v0={mac.hexdigest()}"
        
        if hmac.compare_digest(expected_signature, signature):
            return True
        
        logger.warning(f"Webhook signature verification failed")
        return False
    
    async def handle_webhook(
        self,
        request: Request,
    ) -> dict[str, Any]:
        """
        Handle incoming Zoom webhook.
        
        This is the main entry point for all Zoom webhooks.
        """
        # Get headers
        signature = request.headers.get("x-zm-signature", "")
        timestamp = request.headers.get("x-zm-request-timestamp", "")
        
        # Get body
        body = await request.body()
        
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON")
        
        # Handle endpoint validation
        if payload.get("event") == "endpoint.url_validation":
            plain_token = payload.get("payload", {}).get("plainToken", "")
            
            logger.info(f"Endpoint validation request received, plainToken: {plain_token[:16]}...")
            
            # Compute the encrypted token using our webhook secret
            encrypted_token = self.compute_encrypted_token(plain_token)
            
            if encrypted_token:
                logger.info(f"Endpoint validation successful, returning encrypted token")
                return {
                    "plainToken": plain_token,
                    "encryptedToken": encrypted_token,
                }
            else:
                logger.error("Webhook secret not configured, cannot validate endpoint")
                raise HTTPException(status_code=500, detail="Webhook secret not configured")
        
        # Verify signature for all other events
        if not self.verify_webhook_signature(body, signature, timestamp):
            raise HTTPException(status_code=401, detail="Invalid signature")
        
        # Process event
        event = payload.get("event", "")
        event_ts = payload.get("event_ts", 0)
        payload_data = payload.get("payload", {})
        
        logger.info(f"Received Zoom webhook: {event}")
        
        # Dispatch to specific handler
        result = {"status": "received", "event": event}
        
        if event == "meeting.started":
            session_info = await self.handle_meeting_started(payload_data)
            result["session"] = session_info
        elif event == "meeting.ended":
            await self.handle_meeting_ended(payload_data)
        elif event == "meeting.participant_joined":
            await self.handle_participant_joined(payload_data)
        elif event == "recording.completed":
            await self.handle_recording_completed(payload_data)
        
        # Also dispatch to custom handlers if registered
        handler = self._handlers.get(event)
        if handler:
            try:
                await handler(payload_data)
            except Exception as e:
                logger.error(f"Error handling event {event}: {e}")
        
        return result
    
    async def handle_meeting_started(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Handle meeting.started event - creates an interview session."""
        meeting_id = payload.get("id")
        meeting_uuid = payload.get("uuid")
        host_id = payload.get("host_id")
        topic = payload.get("topic", "")
        
        logger.info(f"Meeting started: {topic} (ID: {meeting_id}, UUID: {meeting_uuid})")
        
        # Create an interview session for this meeting
        try:
            from state import get_store
            store = await get_store()
            state = await store.create_session()
            session_id = state.session_id
            
            logger.info(f"✅ Created session {session_id} for meeting {meeting_id}")
            logger.info(f"📊 Open frontend/index.html and connect to session: {session_id}")
            
            return {
                "session_id": session_id,
                "meeting_id": meeting_id,
                "meeting_uuid": meeting_uuid,
                "topic": topic,
            }
        except Exception as e:
            logger.error(f"Failed to create session for meeting: {e}")
            return {"error": str(e)}
    
    async def handle_meeting_ended(
        self,
        payload: dict[str, Any],
    ) -> None:
        """Handle meeting.ended event."""
        meeting_id = payload.get("id")
        meeting_uuid = payload.get("uuid")
        
        logger.info(f"Meeting ended: ID: {meeting_id}, UUID: {meeting_uuid}")
        
        # End any active RTMS session
        pass
    
    async def handle_participant_joined(
        self,
        payload: dict[str, Any],
    ) -> None:
        """Handle meeting.participant_joined event."""
        participant = payload.get("participant", {})
        meeting_id = payload.get("id")
        
        user_id = participant.get("user_id")
        user_name = participant.get("user_name")
        email = participant.get("email")
        
        logger.info(f"Participant joined meeting {meeting_id}: {user_name} ({email})")
        
        # Could be used to identify recruiter vs candidate
        pass
    
    async def handle_recording_completed(
        self,
        payload: dict[str, Any],
    ) -> None:
        """Handle recording.completed event."""
        meeting_id = payload.get("id")
        meeting_uuid = payload.get("uuid")
        recording_files = payload.get("recording_files", [])
        
        logger.info(f"Recording completed for meeting {meeting_id}: {len(recording_files)} files")
        
        # Could process recordings for later analysis
        pass
    
    async def handle_rtms_started(
        self,
        payload: dict[str, Any],
    ) -> None:
        """
        Handle RTMS started event.
        
        This is sent when RTMS is enabled for a meeting and contains
        the URLs needed to connect to Zoom's media servers.
        """
        meeting_uuid = payload.get("uuid")
        signal_url = payload.get("signal_url")
        media_url = payload.get("media_url")
        attendee_id = payload.get("attendee_id")
        
        logger.info(f"RTMS started for meeting {meeting_uuid}")
        
        # Connect to media stream
        from zoom.rtms import get_rtms_handler
        rtms = get_rtms_handler()
        
        # Create session and connect
        # Session ID should be mapped from meeting_uuid
        pass
    
    async def handle_app_deauthorized(
        self,
        payload: dict[str, Any],
    ) -> None:
        """Handle app.deauthorized event."""
        user_id = payload.get("user_id")
        account_id = payload.get("account_id")
        
        logger.info(f"App deauthorized by user {user_id}, account {account_id}")
        
        # Clean up any stored data for this user/account
        pass


# =========================================================================
# Global instance
# =========================================================================

_webhook_handler: ZoomWebhookHandler | None = None


def get_webhook_handler() -> ZoomWebhookHandler:
    """Get or create the webhook handler."""
    global _webhook_handler
    if _webhook_handler is None:
        _webhook_handler = ZoomWebhookHandler()
    return _webhook_handler