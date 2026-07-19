"""
Zoom Bot Service - Headless Chrome based meeting bot.

This bot joins Zoom meetings via the web client, logs in to Zoom,
and captures audio for real-time transcription.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from uuid import uuid4

from playwright.async_api import async_playwright

from config import settings
from models import TranscriptChunk
from db.repository import db
from state import get_store

logger = logging.getLogger(__name__)


def _build_audio_capture_script(as_iife: bool = False) -> str:
    """JS that hooks AudioContext + <audio> elements to capture PCM16 audio.

    IMPORTANT: this must be installed via BrowserContext.add_init_script()
    (not page.evaluate() after navigation). add_init_script() runs before
    ANY of the page's own scripts execute, in every frame (including
    iframes) and on every navigation. If this hook is applied after the
    meeting UI has already loaded, Zoom's client code has already grabbed
    a reference to the real AudioContext/createMediaStreamSource and the
    monkey-patch below becomes a no-op — that was the root cause of
    audio_chunks_captured staying at 0.

    Captured samples are pushed as plain Arrays of byte values (not raw
    ArrayBuffers) because ArrayBuffers don't reliably round-trip through
    Playwright's evaluate() result serialization.
    """
    body = """
        if (window.audioCaptureInitialized) { return true; }
        window.audioCaptureInitialized = true;
        window.capturedAudioData = [];

        const sampleRate = 16000;
        const OriginalAudioContext = window.AudioContext || window.webkitAudioContext;

        function downsampleTo16k(float32Data, sourceRate, targetRate) {
            if (sourceRate === targetRate) return float32Data;
            const ratio = sourceRate / targetRate;
            const newLength = Math.round(float32Data.length / ratio);
            const result = new Float32Array(newLength);
            let offsetResult = 0;
            let offsetBuffer = 0;
            while (offsetResult < newLength) {
                const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
                let accum = 0, count = 0;
                for (let i = offsetBuffer; i < nextOffsetBuffer && i < float32Data.length; i++) {
                    accum += float32Data[i];
                    count++;
                }
                result[offsetResult] = count > 0 ? accum / count : 0;
                offsetResult++;
                offsetBuffer = nextOffsetBuffer;
            }
            return result;
        }

        function setupProcessor(ctx, source) {
            try {
                if (!window.__loggedCtxRate) {
                    window.__loggedCtxRate = true;
                    console.log("[audio-capture] source AudioContext running at " + ctx.sampleRate + "Hz, will downsample to " + sampleRate + "Hz");
                }
                const processor = ctx.createScriptProcessor(4096, 1, 1);
                processor.onaudioprocess = (event) => {
                    const inputData = event.inputBuffer.getChannelData(0);
                    const resampled = downsampleTo16k(inputData, ctx.sampleRate, sampleRate);
                    const pcmData = new Int16Array(resampled.length);
                    for (let i = 0; i < resampled.length; i++) {
                        const s = Math.max(-1, Math.min(1, resampled[i]));
                        pcmData[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                    }
                    // Plain byte array -> serializes reliably via evaluate()
                    window.capturedAudioData.push(Array.from(new Uint8Array(pcmData.buffer)));
                };
                source.connect(processor);
                processor.connect(ctx.destination);
                console.log("[audio-capture] processor attached");
            } catch (e) {
                console.error("[audio-capture] setupProcessor failed:", e);
            }
        }

        if (OriginalAudioContext) {
            const HookedAudioContext = function(...args) {
                const ctx = new OriginalAudioContext(...args);
                try {
                    const originalCreateMediaStreamSource = ctx.createMediaStreamSource;
                    ctx.createMediaStreamSource = function(stream) {
                        const source = originalCreateMediaStreamSource.call(ctx, stream);
                        console.log("[audio-capture] createMediaStreamSource intercepted");
                        setupProcessor(ctx, source);
                        return source;
                    };
                } catch (e) {
                    console.error("[audio-capture] hooking AudioContext failed:", e);
                }
                return ctx;
            };
            HookedAudioContext.prototype = OriginalAudioContext.prototype;
            window.AudioContext = HookedAudioContext;
            window.webkitAudioContext = HookedAudioContext;
        }

        function hookAudioElement(audio) {
            if (audio.hasAttribute('data-hooked')) return;
            audio.setAttribute('data-hooked', 'true');
            console.log("[audio-capture] hooking <audio> element");

            const checkStream = () => {
                if (audio.srcObject) {
                    try {
                        const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: sampleRate });
                        const source = ctx.createMediaStreamSource(audio.srcObject);
                        setupProcessor(ctx, source);
                    } catch (e) {
                        console.error("[audio-capture] connecting <audio> stream failed:", e);
                    }
                }
            };

            audio.addEventListener('play', checkStream);
            checkStream();
        }

        function armObservers() {
            const observer = new MutationObserver((mutations) => {
                mutations.forEach((mutation) => {
                    mutation.addedNodes.forEach((node) => {
                        if (node.tagName === 'AUDIO') {
                            hookAudioElement(node);
                        } else if (node.querySelectorAll) {
                            node.querySelectorAll('audio').forEach(hookAudioElement);
                        }
                    });
                });
            });
            observer.observe(document.documentElement || document.body, { childList: true, subtree: true });

            setInterval(() => {
                document.querySelectorAll('audio').forEach(hookAudioElement);
            }, 1000);

            const originalCreateElement = document.createElement;
            document.createElement = function(tagName, ...args) {
                const el = originalCreateElement.call(document, tagName, ...args);
                if (tagName.toLowerCase() === 'audio') {
                    setTimeout(() => hookAudioElement(el), 100);
                }
                return el;
            };

            document.querySelectorAll('audio').forEach(hookAudioElement);
        }

        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', armObservers);
        } else {
            armObservers();
        }

        console.log("[audio-capture] hook installed");
        return true;
    """
    if as_iife:
        return f"() => {{\n{body}\n}}"
    # add_init_script wraps top-level statements automatically; no wrapper needed
    return body


@dataclass
class BotSession:
    """Active bot session."""
    session_id: str
    meeting_id: str
    context_obj: Optional[Any] = None  # Playwright browser context
    page: Optional[Any] = None  # Playwright page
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
    bot_password: str
    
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
    
    Manages bots that join meetings, reuse sessions via persistent context,
    and capture audio for transcription.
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
    
    def _parse_meeting_url(self, meeting_id_or_url: str) -> tuple[str, Optional[str]]:
        """
        Parse Zoom meeting invite URL or ID.
        Returns: (meeting_id, meeting_password)
        """
        url_clean = meeting_id_or_url.strip()
        
        # Check if it is a numeric ID
        if re.match(r'^\d+$', url_clean.replace(" ", "").replace("-", "")):
            return url_clean.replace(" ", "").replace("-", ""), None
            
        # Parse invite URL
        # e.g., https://zoom.us/j/1234567890?pwd=abc
        match = re.search(r'/j/(\d+)', url_clean)
        if not match:
            # Check wc path format
            match = re.search(r'/wc/join/(\d+)', url_clean)
        if not match:
            # Check wc start/join format
            match = re.search(r'/wc/(\d+)/join', url_clean)
            
        if match:
            meeting_id = match.group(1)
            pwd_match = re.search(r'[?&]pwd=([^&]+)', url_clean)
            pwd = pwd_match.group(1) if pwd_match else None
            return meeting_id, pwd
            
        # Fallback to returning input as ID
        return url_clean, None

    async def _ensure_logged_in(self, page: Any) -> None:
        """Check if logged in to Zoom, and if not, execute login flow."""
        bot_email = self._config.bot_email if self._config else settings.bot_email
        bot_password = self._config.bot_password if self._config else settings.bot_password
        
        if not bot_email or not bot_password:
            logger.warning("BOT_EMAIL or BOT_PASSWORD not configured. Joining as Guest.")
            return

        logger.info("Checking Zoom authentication status...")
        try:
            await page.goto("https://zoom.us/profile", wait_until="networkidle", timeout=20000)
            if "signin" in page.url or "login" in page.url:
                logger.info("Not logged in. Performing login...")
                await self._perform_login(page, bot_email, bot_password)
            else:
                logger.info("Already logged in to Zoom!")
        except Exception as e:
            logger.warning(f"Error checking login status, attempting login anyway: {e}")
            await self._perform_login(page, bot_email, bot_password)

    async def _perform_login(self, page: Any, email: str, secret: str) -> None:
        """Log in to Zoom via Web interface."""
        logger.info(f"Navigating to Zoom Sign-in page...")
        await page.goto("https://zoom.us/signin", wait_until="networkidle", timeout=30000)
        
        # Fill email
        email_selectors = ['input[type="email"]', '#email', 'input[placeholder*="Email"]', 'input[name="email"]']
        email_filled = False
        for s in email_selectors:
            try:
                await page.wait_for_selector(s, timeout=4000)
                await page.fill(s, email)
                email_filled = True
                break
            except Exception:
                continue
        if not email_filled:
            raise RuntimeError("Failed to locate email input on Zoom signin page")
            
        # Fill password
        password_selectors = ['input[type="password"]', '#password', 'input[placeholder*="Password"]', 'input[name="password"]']
        password_filled = False
        for s in password_selectors:
            try:
                await page.wait_for_selector(s, timeout=4000)
                await page.fill(s, secret)
                password_filled = True
                break
            except Exception:
                continue
        if not password_filled:
            raise RuntimeError("Failed to locate password input on Zoom signin page")
            
        # Submit form
        signin_selectors = ['button.signin', '#login-form button.signin', 'button:has-text("Sign In")', 'button[type="submit"]']
        clicked = False
        for s in signin_selectors:
            try:
                btn = await page.query_selector(s)
                if btn:
                    await btn.click()
                    clicked = True
                    break
            except Exception:
                continue
        if not clicked:
            raise RuntimeError("Failed to click sign-in button")
            
        # Wait for redirect
        try:
            await page.wait_for_function(
                "() => !window.location.href.includes('signin') && !window.location.href.includes('login')",
                timeout=20000
            )
            logger.info("Successfully authenticated with Zoom")
        except Exception as e:
            logger.error(f"Login redirection timed out: {e}")
            body = await page.inner_text("body")
            if "captcha" in body.lower() or "verification" in body.lower():
                logger.error("CAPTCHA / Verification challenge detected. Run in headful mode once to bypass.")
            raise RuntimeError("Authentication redirection failed")

    async def join_meeting(
        self,
        meeting_id: str,
        meeting_password: Optional[str] = None,
        display_name: Optional[str] = None,
        interview_session_id: Optional[str] = None,
    ) -> BotSession:
        """
        Join a Zoom meeting with the bot.
        """
        if self._playwright is None:
            await self.initialize()
            
        session_id = str(uuid4())
        logger.info(f"Bot joining meeting {meeting_id}, session {session_id}")
        
        # Parse URL
        actual_meeting_id, pwd = self._parse_meeting_url(meeting_id)
        if not pwd and meeting_password:
            pwd = meeting_password
            
        # Update session status to JOINING
        store = await get_store()
        if interview_session_id:
            await store.update_session_status(interview_session_id, "JOINING")
            await db.update_session_status(interview_session_id, "JOINING")
            
        try:
            # Use persistent context to save login state
            user_data_dir = os.path.abspath(settings.bot_user_data_dir)
            context_obj = await self._playwright.chromium.launch_persistent_context(
                user_data_dir=user_data_dir,
                headless=settings.bot_headless,
                args=[
                    '--disable-blink-features=AutomationControlled',
                    '--disable-infobars',
                    '--no-sandbox',
                    '--disable-setuid-sandbox',
                    '--use-fake-ui-for-media-stream',
                    '--use-fake-device-for-media-stream',
                ],
                viewport={'width': 1280, 'height': 720},
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            )
            
            # Set default timeout
            context_obj.set_default_timeout(30000)

            # Install the audio-capture hook BEFORE any page/frame loads.
            # This must happen before page.goto() — Zoom's own client code
            # creates its AudioContext during the join flow, and a hook
            # installed after that point is too late to intercept anything.
            await context_obj.add_init_script(script=_build_audio_capture_script())

            page = await context_obj.new_page()

            # Forward in-page console/errors to our logger — this is what
            # gives visibility into why capture succeeds or fails instead
            # of guessing from an opaque audio_chunks_captured: 0.
            page.on("console", lambda msg: logger.info(f"[bot:{session_id}] console.{msg.type}: {msg.text}"))
            page.on("pageerror", lambda exc: logger.error(f"[bot:{session_id}] pageerror: {exc}"))

            # Check login
            await self._ensure_logged_in(page)
            
            # Create session object
            session = BotSession(
                session_id=session_id,
                meeting_id=actual_meeting_id,
                context_obj=context_obj,
                page=page,
                interview_session_id=interview_session_id,
            )
            
            # Construct web client join URL
            join_url = f"https://zoom.us/wc/{actual_meeting_id}/join"
            if pwd:
                join_url += f"?pwd={pwd}"
                
            bot_name = display_name or (self._config.bot_name if self._config else settings.bot_name)
            
            # Navigate and handle flow with retry logic
            join_success = False
            last_err = None
            
            for attempt in range(1, settings.bot_join_retries + 1):
                try:
                    logger.info(f"Navigation attempt {attempt} to {join_url}...")
                    await page.goto(join_url, wait_until='networkidle', timeout=settings.bot_join_timeout_seconds * 1000)
                    
                    await self._handle_join_flow(page, bot_name, pwd)
                    await self._verify_joined(page)
                    
                    join_success = True
                    break
                except Exception as e:
                    logger.warning(f"Join attempt {attempt} failed: {e}")
                    last_err = e
                    await asyncio.sleep(5)
            
            if not join_success:
                raise RuntimeError(f"Failed to join after {settings.bot_join_retries} retries. Last error: {last_err}")
                
            # Session is active and verified!
            session.is_active = True
            self._sessions[session_id] = session
            self._meeting_to_session[actual_meeting_id] = session_id
            
            if interview_session_id:
                await store.update_session_status(interview_session_id, "CONNECTED")
                await db.update_session_status(interview_session_id, "CONNECTED")
                
            logger.info(f"Bot successfully joined meeting {actual_meeting_id} and verified.")
            
            # Start audio capture
            asyncio.create_task(self._capture_audio(session))
            
            return session
            
        except Exception as e:
            logger.error(f"Failed to join meeting: {e}")
            if interview_session_id:
                await store.update_session_status(interview_session_id, "FAILED")
                await db.update_session_status(interview_session_id, "FAILED")
            raise
    
    async def _handle_join_flow(
        self,
        page: Any,
        display_name: str,
        password: Optional[str] = None,
    ) -> None:
        """Handle Zoom web client join flow."""
        # Wait for name input or bypass if already logged in and prefilled
        try:
            name_input = await page.wait_for_selector('input[name="name"], input[placeholder*="name"], input[aria-label*="name"]', timeout=8000)
            if name_input:
                await name_input.fill(display_name)
        except Exception:
            logger.debug("Name input field not found or prefilled")
            
        # Click join button
        try:
            join_btn = await page.wait_for_selector('button[type="submit"], button:has-text("Join")', timeout=5000)
            if join_btn:
                await join_btn.click()
        except Exception:
            logger.debug("Join button click skipped")
            
        # Handle "Join with Computer Audio" dialog
        try:
            audio_btn = await page.wait_for_selector('button:has-text("Join with Computer Audio")', timeout=15000)
            if audio_btn:
                await audio_btn.click()
                logger.info("Clicked 'Join with Computer Audio'")
        except Exception:
            logger.debug("Computer Audio dialog did not appear or auto-joined")

    async def _verify_joined(self, page: Any) -> None:
        """Verify the bot is actually in the meeting."""
        timeout_ms = settings.bot_verify_timeout_seconds * 1000
        selectors = [
            '[data-testid="meeting-container"]',
            '.meeting-client',
            'button[aria-label="Leave"]',
            'button:has-text("Leave")'
        ]

        # Wrap each coroutine in a Task — asyncio.wait() no longer accepts bare coroutines
        tasks = [asyncio.create_task(page.wait_for_selector(s, timeout=timeout_ms)) for s in selectors]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

        # Cancel pending tasks
        for task in pending:
            task.cancel()

        # If none of the tasks succeeded, raise error
        exceptions = [t.exception() for t in done if t.exception()]
        if len(exceptions) == len(done):
            raise RuntimeError("Verification timed out - bot did not reach meeting interface")

        logger.info("Join verified successfully.")

    async def _capture_audio(self, session: BotSession) -> None:
        """Capture audio from the meeting."""
        from stt.deepgram_client import get_stt_service
        from models import TranscriptChunk
        
        try:
            stt_service = get_stt_service()
            
            async def on_transcript(chunk: TranscriptChunk):
                session.transcript_segments += 1
                if self._on_transcript_callback:
                    await self._on_transcript_callback(session.interview_session_id, chunk)
            
            # Start Deepgram session
            await stt_service.start_session(
                session_id=session.session_id,
                on_transcript=on_transcript
            )
            
            # The capture hook is already active — it was installed via
            # context.add_init_script() in join_meeting(), before the page
            # ever navigated. Just confirm it's armed and start polling.
            is_armed = await session.page.evaluate("typeof window.capturedAudioData !== 'undefined'")
            logger.info(f"Audio capture hook armed={is_armed} for session {session.session_id}")
            asyncio.create_task(self._poll_audio_data(session))

        except Exception as e:
            logger.error(f"Audio capture error for session {session.session_id}: {e}")

    async def _inject_audio_capture(self, session: BotSession) -> None:
        """Re-arm the hook if it ever gets detached (e.g. a hard page
        reload mid-meeting bypasses add_init_script timing guarantees in
        rare cases). Safe to call repeatedly — the JS itself is idempotent."""
        try:
            await session.page.evaluate(_build_audio_capture_script(as_iife=True))
        except Exception as e:
            logger.error(f"Failed to re-inject audio capture: {e}")

    async def _poll_audio_data(self, session: BotSession) -> None:
        """Poll captured audio data and send to Deepgram."""
        from stt.deepgram_client import get_stt_service
        
        stt_service = get_stt_service()
        
        # Update session status to STREAMING
        if session.interview_session_id:
            store = await get_store()
            await store.update_session_status(session.interview_session_id, "STREAMING")
            await db.update_session_status(session.interview_session_id, "STREAMING")
        
        while session.is_active:
            try:
                # Check if script is still active
                is_injected = await session.page.evaluate("typeof window.capturedAudioData !== 'undefined'")
                if not is_injected:
                    logger.warning("Audio capture script detached. Re-injecting...")
                    await self._inject_audio_capture(session)
                    await asyncio.sleep(0.5)
                    continue
                
                # Get captured audio data from page
                audio_buffers = await session.page.evaluate("window.capturedAudioData.splice(0, 20) || []")
                
                if audio_buffers:
                    for buffer in audio_buffers:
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
                except Exception:
                    pass
            
            # Close browser context (closes pages)
            if session.context_obj:
                await session.context_obj.close()
            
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
                
            # Update session state to ended
            if session.interview_session_id:
                store = await get_store()
                await store.update_session_status(session.interview_session_id, "ENDED")
                await db.update_session_status(session.interview_session_id, "ENDED")
            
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
            config = BotConfig(
                zoom_client_id=settings.zoom_client_id,
                zoom_client_secret=settings.zoom_client_secret,
                zoom_account_id=settings.zoom_account_id,
                bot_email=settings.bot_email,
                bot_password=settings.bot_password,
                bot_name=settings.bot_name,
                deepgram_api_key=settings.deepgram_api_key,
            )
        _bot_service = ZoomBotService(config)
        
    return _bot_service