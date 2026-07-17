"""
Zoom Bot Service - Headless Chrome based meeting bot.

This bot joins Zoom meetings via the web client and captures audio
for real-time transcription.

Requirements:
    - Playwright for browser automation
    - Dedicated Zoom user account for the bot
    - Server-to-Server OAuth credentials
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass
class BotSession:
    """Active bot session."""
    session_id: str
    meeting_id: str
    meeting_uuid: Optional[str] = None
    browser: Optional[Any] = None
    page: Optional[Any] = None
    is_active: bool = False
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    interview_session_id: Optional[str] = None
    
    # Audio capture
    audio_stream: Optional[Any] = None
    deepgram_connection: Optional[Any] = None
    transcript_segments: int = 0
    audio_chunks_captured: int = 0


@dataclass
class BotConfig:
    """Configuration for the Zoom bot."""
    # Zoom credentials
    zoom_client_id: str
    zoom_client_secret: str
    zoom_account_id: str
    bot_email: str  # Dedicated Zoom user for the bot
    
    # Bot display
    bot_name: str = "AI Interview Copilot"
    
    # Audio settings
    sample_rate: int = 16000
    channels: int = 1
    
    # Deepgram
    deepgram_api_key: str = ""


class ZoomBotService:
    """
    Zoom Meeting Bot Service.
    
    Manages bots that join meetings and capture audio for transcription.
    """
    
    def __init__(self, config: Optional[BotConfig] = None) -> None:
        self._config = config
        self._sessions: dict[str, BotSession] = {}
        self._meeting_to_session: dict[str, str] = {}
        self._playwright = None
        self._on_transcript_callback: Optional[Callable] = None
    
    async def initialize(self) -> None:
        """Initialize the bot service."""
        try:
            from playwright.async_api import async_playwright
            
            self._playwright = await async_playwright().start()
            logger.info("Zoom Bot Service initialized")
        except ImportError:
            logger.error("Playwright not installed. Run: pip install playwright && playwright install chromium")
            raise RuntimeError("Playwright not installed. Run: pip install playwright && playwright install chromium")
        except Exception as e:
            logger.error(f"Failed to initialize Playwright: {e}")
            raise
    
    async def shutdown(self) -> None:
        """Shutdown all bot sessions."""
        for session_id in list(self._sessions.keys()):
            await self.leave_meeting(session_id)
        
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None
        
        logger.info("Zoom Bot Service shutdown complete")
    
    def set_transcript_callback(self, callback: Callable) -> None:
        """Set callback for transcript processing."""
        self._on_transcript_callback = callback
    
    async def join_meeting(
        self,
        meeting_id: str,
        meeting_password: Optional[str] = None,
        display_name: Optional[str] = None,
    ) -> BotSession:
        """
        Join a Zoom meeting with the bot.
        
        Args:
            meeting_id: Zoom meeting ID (numeric or UUID)
            meeting_password: Meeting password if required
            display_name: Display name for the bot in the meeting
            
        Returns:
            BotSession object
        """
        if self._playwright is None:
            await self.initialize()
        
        session_id = str(uuid4())
        
        logger.info(f"Bot joining meeting {meeting_id}, session {session_id}")
        
        try:
            # Launch browser
            browser = await self._playwright.chromium.launch(
                headless=True,
                args=[
                    '--disable-blink-features=AutomationControlled',
                    '--disable-infobars',
                    '--no-sandbox',
                    '--disable-setuid-sandbox',
                    '--use-fake-ui-for-media-stream',  # Auto-accept media permissions
                    '--use-fake-device-for-media-stream',
                ]
            )
            
            context = await browser.new_context(
                viewport={'width': 1280, 'height': 720},
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            )
            
            page = await context.new_page()
            
            # Create session
            session = BotSession(
                session_id=session_id,
                meeting_id=meeting_id,
                browser=browser,
                page=page,
            )
            
            # Navigate to Zoom join URL
            join_url = f"https://zoom.us/wc/{meeting_id}/join"
            await page.goto(join_url, wait_until='networkidle', timeout=30000)
            
            # Wait for and handle join flow
            bot_name = display_name or (self._config.bot_name if self._config else "AI Interview Copilot")
            await self._handle_join_flow(page, bot_name, meeting_password)
            
            session.is_active = True
            self._sessions[session_id] = session
            self._meeting_to_session[meeting_id] = session_id
            
            logger.info(f"Bot successfully joined meeting {meeting_id}")
            
            # Start audio capture
            asyncio.create_task(self._capture_audio(session))
            
            return session
            
        except Exception as e:
            logger.error(f"Failed to join meeting {meeting_id}: {e}")
            raise
    
    async def _handle_join_flow(
        self,
        page,
        display_name: str,
        password: Optional[str] = None,
    ) -> None:
        """Handle Zoom web client join flow."""
        from playwright.async_api import TimeoutError as PlaywrightTimeout
        
        try:
            # Wait for name input and enter bot name
            await page.wait_for_selector('input[placeholder*="name"], input[aria-label*="name"]', timeout=10000)
            await page.fill('input[placeholder*="name"], input[aria-label*="name"]', display_name)
            
            # Handle password if provided
            if password:
                try:
                    password_input = await page.query_selector('input[type="password"]')
                    if password_input:
                        await password_input.fill(password)
                except:
                    pass
            
            # Click join button
            join_button = await page.query_selector('button:has-text("Join"), button[type="submit"]')
            if join_button:
                await join_button.click()
            
            # Handle "Join with Computer Audio" dialog
            try:
                await page.wait_for_selector('button:has-text("Join with Computer Audio")', timeout=15000)
                await page.click('button:has-text("Join with Computer Audio")')
            except PlaywrightTimeout:
                pass  # May not appear in all cases
            
            # Wait for meeting UI
            await page.wait_for_selector('[data-testid="meeting-container"], .meeting-client', timeout=30000)
            
            logger.info("Bot successfully passed join flow")
            
        except PlaywrightTimeout as e:
            logger.warning(f"Timeout in join flow: {e}")
            # Continue anyway as the meeting might still be joined

    async def _capture_audio(self, session: BotSession) -> None:
        """Capture audio from the meeting."""
        from stt.deepgram_client import get_stt_service
        from models import TranscriptChunk
        
        try:
            # Initialize Deepgram
            stt_service = get_stt_service()
            
            # Define transcript callback
            async def on_transcript(chunk: TranscriptChunk):
                session.transcript_segments += 1
                
                # Call external callback if set
                if self._on_transcript_callback:
                    await self._on_transcript_callback(session.interview_session_id, chunk)
            
            # Start Deepgram session
            await stt_service.start_session(
                session_id=session.session_id,
                on_transcript=on_transcript
            )
            
            # Inject audio capture script into page
            await self._inject_audio_capture(session)
            
            logger.info(f"Audio capture started for session {session.session_id}")
            
        except Exception as e:
            logger.error(f"Audio capture error: {e}")

    async def _inject_audio_capture(self, session: BotSession) -> None:
        """Inject JavaScript to capture audio from the meeting."""
        # This script captures audio from the Web Audio API
        capture_script = """
        () => {
            // Hook into Web Audio API
            const originalAudioContext = window.AudioContext || window.webkitAudioContext;
            
            window.capturedAudioData = [];
            
            // Find all audio elements and capture their streams
            const audioElements = document.querySelectorAll('audio');
            audioElements.forEach(audio => {
                if (audio.srcObject) {
                    const audioContext = new originalAudioContext({ sampleRate: 16000 });
                    const source = audioContext.createMediaStreamSource(audio.srcObject);
                    const processor = audioContext.createScriptProcessor(4096, 1, 1);
                    
                    processor.onaudioprocess = (event) => {
                        const inputData = event.inputBuffer.getChannelData(0);
                        // Convert to 16-bit PCM
                        const pcmData = new Int16Array(inputData.length);
                        for (let i = 0; i < inputData.length; i++) {
                            const s = Math.max(-1, Math.min(1, inputData[i]));
                            pcmData[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                        }
                        // Store for pickup
                        window.capturedAudioData.push(pcmData.buffer);
                    };
                    
                    source.connect(processor);
                    processor.connect(audioContext.destination);
                }
            });
            
            return true;
        }
        """
        
        try:
            await session.page.evaluate(capture_script)
            
            # Start polling for audio data
            asyncio.create_task(self._poll_audio_data(session))
            
        except Exception as e:
            logger.error(f"Failed to inject audio capture: {e}")

    async def _poll_audio_data(self, session: BotSession) -> None:
        """Poll captured audio data and send to Deepgram."""
        from stt.deepgram_client import get_stt_service
        
        stt_service = get_stt_service()
        
        while session.is_active:
            try:
                # Get captured audio data from page
                audio_buffers = await session.page.evaluate("window.capturedAudioData.splice(0, 10) || []")
                
                if audio_buffers:
                    for buffer in audio_buffers:
                        # Convert back to bytes
                        audio_bytes = bytes(buffer)
                        await stt_service.send_audio(session.session_id, audio_bytes)
                        session.audio_chunks_captured += 1
                
                await asyncio.sleep(0.1)  # Poll every 100ms
                
            except Exception as e:
                logger.error(f"Error polling audio: {e}")
                await asyncio.sleep(1)

    async def leave_meeting(self, session_id: str) -> dict:
        """Leave the meeting and cleanup."""
        session = self._sessions.get(session_id)
        if not session:
            return {"status": "not_found", "session_id": session_id}
        
        session.is_active = False
        
        try:
            # End Deepgram session
            from stt.deepgram_client import get_stt_service
            stt_service = get_stt_service()
            await stt_service.end_session(session_id)
            
            # Leave meeting via UI
            if session.page:
                try:
                    leave_button = await session.page.query_selector('button[aria-label="Leave"], button:has-text("Leave")')
                    if leave_button:
                        await leave_button.click()
                        await asyncio.sleep(1)
                        confirm_button = await session.page.query_selector('button:has-text("Leave Meeting")')
                        if confirm_button:
                            await confirm_button.click()
                except:
                    pass
            
            # Close browser
            if session.browser:
                await session.browser.close()
            
            # Clean up
            stats = {
                "session_id": session_id,
                "meeting_id": session.meeting_id,
                "audio_chunks_captured": session.audio_chunks_captured,
                "transcript_segments": session.transcript_segments,
                "duration_seconds": (datetime.now(timezone.utc) - session.started_at).total_seconds(),
            }
            
            del self._sessions[session_id]
            if session.meeting_id in self._meeting_to_session:
                del self._meeting_to_session[session.meeting_id]
            
            logger.info(f"Bot left meeting {session.meeting_id}: {stats}")
            return stats
            
        except Exception as e:
            logger.error(f"Error leaving meeting: {e}")
            return {"status": "error", "error": str(e)}

    def get_session(self, session_id: str) -> Optional[BotSession]:
        """Get a bot session."""
        return self._sessions.get(session_id)

    def get_session_by_meeting(self, meeting_id: str) -> Optional[BotSession]:
        """Get session by meeting ID."""
        session_id = self._meeting_to_session.get(meeting_id)
        if session_id:
            return self._sessions.get(session_id)
        return None

    async def list_sessions(self) -> list[dict]:
        """List all active sessions."""
        return [
            {
                "session_id": s.session_id,
                "meeting_id": s.meeting_id,
                "is_active": s.is_active,
                "interview_session_id": s.interview_session_id,
                "started_at": s.started_at.isoformat(),
            }
            for s in self._sessions.values()
        ]


# Global bot service instance
_bot_service: Optional[ZoomBotService] = None


def get_bot_service(config: Optional[BotConfig] = None) -> ZoomBotService:
    """Get or create the bot service."""
    global _bot_service
    
    if _bot_service is None:
        if config is None:
            from config import settings
            
            config = BotConfig(
                zoom_client_id=settings.zoom_client_id,
                zoom_client_secret=settings.zoom_client_secret,
                zoom_account_id=settings.zoom_account_id,
                bot_email=os.environ.get("BOT_EMAIL", "bot@example.com"),
                bot_name="AI Interview Copilot",
                deepgram_api_key=settings.deepgram_api_key,
            )
        
        _bot_service = ZoomBotService(config)
    
    return _bot_service