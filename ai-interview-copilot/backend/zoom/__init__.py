"""
Zoom Integration Module for AI Interview Copilot.

Provides real-time integration with Zoom meetings via:
  - Zoom Apps SDK for in-meeting experience
  - RTMS (Real-Time Media Streaming) for audio
  - Server-to-Server OAuth for API access
  - Webhooks for event notifications
"""

from zoom.client import ZoomClient
from zoom.rtms import ZoomRTMSHandler
from zoom.webhooks import ZoomWebhookHandler
from zoom.auth import ZoomAuth

__all__ = [
    "ZoomClient",
    "ZoomRTMSHandler",
    "ZoomWebhookHandler",
    "ZoomAuth",
]