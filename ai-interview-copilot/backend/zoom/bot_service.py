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
import re
import tempfile
from re import Pattern
from urllib.parse import quote_plus
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

from models import Participant, SpeakerRole
 
logger = logging.getLogger(__name__)
 
 
class ZoomJoinBlockedError(RuntimeError):
    """Raised when Zoom shows a non-joinable page state."""

    def __init__(self, state: str):
        self.state = state
        super().__init__(f"Zoom join blocked by page state: {state}")


@dataclass
class BotSession:
    """Active bot session."""
    session_id: str
    meeting_id: str
    meeting_uuid: Optional[str] = None
    browser: Optional[Any] = None
    page: Optional[Any] = None
    context: Optional[Any] = None
    is_active: bool = False
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    interview_session_id: Optional[str] = None
    display_name: str = "Eazy Recruit Bot"
    bot_participant: Participant | None = None
    heartbeat_task: asyncio.Task | None = None
    audio_task: asyncio.Task | None = None
    audio_poll_task: asyncio.Task | None = None
   
    # Audio capture
    audio_stream: Optional[Any] = None
    deepgram_connection: Optional[Any] = None
    stt_session_id: Optional[str] = None
    transcript_segments: int = 0
    audio_chunks_captured: int = 0
    audio_capture_failed: bool = False
    first_pcm_logged: bool = False
    first_deepgram_audio_logged: bool = False
 
 
@dataclass
class BotConfig:
    """Configuration for the Zoom bot."""
    # Zoom credentials
    zoom_client_id: str
    zoom_client_secret: str
    zoom_account_id: str
    bot_email: str  # Dedicated Zoom user for the bot
    bot_password: str = ""
   
    # Bot display
    bot_name: str = "Eazy Recruit Bot"
   
    # Audio settings
    sample_rate: int = 16000
    channels: int = 1
   
    # Deepgram
    deepgram_api_key: str = ""
    user_data_dir: str = ".playwright/zoom-bot"
    headless: bool = True
    login_required: bool = False
    debug_dir: str = "data/zoom-debug"
    # TEMP DEBUG SETTINGS: restore to 90 seconds / 3 retries after diagnosis.
    join_timeout_seconds: int = 30
    max_join_retries: int = 1
 
 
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

            logger.info("Playwright action starting: async_playwright().start()")
            self._playwright = await async_playwright().start()
            logger.info("Playwright action completed: async_playwright().start()")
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

    @staticmethod
    def _resolve_writable_path(path_value: str, fallback_name: str) -> Path:
        """Resolve bot runtime paths without depending on a writable cwd."""
        configured_path = Path(path_value).expanduser()
        if configured_path.is_absolute():
            configured_path.mkdir(parents=True, exist_ok=True)
            return configured_path

        candidates = [
            Path(__file__).resolve().parents[2] / configured_path,
            Path.cwd() / configured_path,
            Path(tempfile.gettempdir()) / "ai-interview-copilot" / fallback_name,
        ]
        last_error: Exception | None = None
        for candidate in candidates:
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                return candidate
            except OSError as exc:
                last_error = exc
                logger.warning("Bot runtime path is not writable: %s (%s)", candidate, exc)

        raise RuntimeError(f"Unable to create writable bot runtime path for {path_value}: {last_error}")
   
    async def join_meeting(
        self,
        meeting_id: str,
        invite_url: Optional[str] = None,
        meeting_password: Optional[str] = None,
        display_name: Optional[str] = None,
        interview_session_id: Optional[str] = None,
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
        bot_name = display_name or (self._config.bot_name if self._config else "Eazy Recruit Bot")
       
        logger.info(f"Bot joining meeting {meeting_id}, session {session_id}")
       
        last_error: Exception | None = None
        for attempt in range(1, (self._config.max_join_retries if self._config else 3) + 1):
            session: BotSession | None = None
            try:
                logger.info("Playwright action starting: browser/context launch for session %s", session_id)
                context = await self._new_persistent_context(session_id=session_id)
                logger.info("Playwright action completed: browser/context launch for session %s", session_id)
                logger.info("Playwright action starting: context.new_page() for session %s", session_id)
                page = await context.new_page()
                logger.info("Playwright action completed: context.new_page() for session %s", session_id)
                self._attach_page_logging(page, session_id)
                await self._save_debug_step(page, session_id, "01_browser_started")
                session = BotSession(
                    session_id=session_id,
                    meeting_id=meeting_id,
                    context=context,
                    page=page,
                    interview_session_id=interview_session_id,
                    display_name=bot_name,
                )

                await self._ensure_logged_in(page)
                join_urls = self._build_join_urls(meeting_id, meeting_password, invite_url)
                joined = False
                route_errors: list[str] = []
                for route_index, join_url in enumerate(join_urls, start=1):
                    try:
                        route_signin_retried = False
                        while True:
                            try:
                                logger.info(
                                    "Zoom bot attempt %s/%s route %s/%s: %s",
                                    attempt,
                                    self._config.max_join_retries if self._config else 3,
                                    route_index,
                                    len(join_urls),
                                    self._redact_url(join_url),
                                )
                                logger.info("[ZOOM STEP] Page loading: %s", self._redact_url(join_url))
                                await page.goto(join_url, wait_until="domcontentloaded", timeout=30000)
                                logger.info("[ZOOM STEP] Page loaded: %s", self._redact_url(page.url))
                                await self._save_debug_step(page, session_id, "02_zoom_loaded")
                                if not await self._handle_join_flow(page, bot_name, meeting_password, session_id=session_id):
                                    raise RuntimeError("Zoom join flow timed out before meeting UI was detected")
                                await self._verify_joined(page, bot_name, session_id=session_id)
                                joined = True
                                break
                            except ZoomJoinBlockedError as block_error:
                                if (
                                    block_error.state in {"captcha", "signin_required"}
                                    and not route_signin_retried
                                    and self._has_real_bot_credentials()
                                ):
                                    logger.info(
                                        "Zoom requires signed-in human verification state=%s; signing in bot account and retrying route",
                                        block_error.state,
                                    )
                                    await self._ensure_logged_in(page, force=True)
                                    route_signin_retried = True
                                    continue
                                if block_error.state in {"captcha", "signin_required"} and not self._has_real_bot_credentials():
                                    raise RuntimeError(
                                        "Zoom is blocking guest web-client automation and requires sign-in. "
                                        "Configure a real dedicated Zoom account with BOT_EMAIL/BOT_PASSWORD "
                                        "and set BOT_LOGIN_REQUIRED=true, then sign in once if Zoom asks for MFA."
                                    ) from block_error
                                raise
                        if joined:
                            break
                    except Exception as route_error:
                        route_errors.append(f"{self._redact_url(join_url)} -> {route_error}")
                        logger.exception(
                            "Playwright route exception on attempt %s route %s",
                            attempt,
                            route_index,
                        )
                        await self._save_debug_artifacts(
                            page,
                            session_id,
                            f"attempt-{attempt}-route-{route_index}-failed",
                        )
                        logger.warning(
                            "Zoom route %s/%s failed on attempt %s: %s",
                            route_index,
                            len(join_urls),
                            attempt,
                            route_error,
                        )

                if not joined:
                    raise RuntimeError("; ".join(route_errors) or "No Zoom join route succeeded")

                session.is_active = True
                session.bot_participant = Participant(
                    participant_id=f"bot-{session_id}",
                    display_name=bot_name,
                    role=SpeakerRole.BOT,
                    zoom_user_id=self._config.bot_email if self._config else None,
                )
                self._sessions[session_id] = session
                self._meeting_to_session[meeting_id] = session_id

                logger.info("Bot verified in meeting %s on attempt %s", meeting_id, attempt)
                session.audio_task = asyncio.create_task(self._capture_audio(session))
                session.heartbeat_task = asyncio.create_task(self._heartbeat(session))
                return session
            except Exception as e:
                last_error = e
                logger.warning("Bot join attempt %s/%s failed: %s", attempt, self._config.max_join_retries if self._config else 3, e)
                if session:
                    await self._close_session_browser(session)
                await asyncio.sleep(min(2 * attempt, 10))

        raise RuntimeError(f"Failed to join Zoom meeting after retries: {last_error}")

    async def _new_persistent_context(self, session_id: str | None = None):
        """Create a persistent browser context so Zoom login is reused."""
        user_data_dir = self._resolve_writable_path(
            self._config.user_data_dir if self._config else ".playwright/zoom-bot",
            "zoom-bot-profile",
        )
        logger.info(
            "Playwright context settings: user_data_dir=%s headless=%s session_id=%s args=%s",
            user_data_dir,
            self._config.headless if self._config else True,
            session_id,
            [
                "--disable-blink-features=AutomationControlled",
                "--disable-infobars",
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--autoplay-policy=no-user-gesture-required",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )
        context = await self._playwright.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            headless=self._config.headless if self._config else True,
            viewport={"width": 1280, "height": 720},
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            permissions=["microphone"],
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-infobars",
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--autoplay-policy=no-user-gesture-required",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )
        await context.add_init_script(self._audio_capture_script())
        logger.info("Zoom audio capture init script registered for session %s", session_id)
        return context

    def _attach_page_logging(self, page, session_id: str) -> None:
        """Capture browser-side errors that explain failed Zoom joins."""
        page.on(
            "console",
            lambda msg: logger.debug(
                "Zoom page console %s [%s]: %s",
                session_id,
                msg.type,
                msg.text[:500],
            ),
        )
        page.on(
            "pageerror",
            lambda exc: logger.warning("Zoom page error %s: %s", session_id, exc),
        )
        page.on(
            "requestfailed",
            lambda request: logger.warning(
                "Zoom request failed %s: %s %s",
                session_id,
                request.url,
                request.failure,
            ),
        )
        page.on(
            "dialog",
            lambda dialog: logger.info(
                "Browser dialog detected %s: %s",
                session_id,
                dialog.message,
            ),
        )

    async def _ensure_logged_in(self, page, force: bool = False) -> None:
        """Optionally log into Zoom once; persistent context keeps the session."""
        if not self._config or (not force and not self._config.login_required):
            logger.info("Zoom bot login not required; joining as web guest")
            return
        if not self._has_real_bot_credentials():
            logger.info("BOT_EMAIL/BOT_PASSWORD are not configured with a real Zoom bot account; joining as web guest")
            return

        await page.goto("https://zoom.us/profile", wait_until="domcontentloaded", timeout=30000)
        if "signin" not in page.url and "login" not in page.url:
            logger.info("Zoom persistent session already authenticated")
            return

        await page.goto("https://zoom.us/signin", wait_until="domcontentloaded")

        email = page.locator(email_selector)
        await email.wait_for(state="visible")
        await email.fill(self._config.bot_email)

        # Click Continue / Next first
        await self._click_first_available(
            page,
            [
                'button[type="submit"]',
                'button:has-text("Continue")',
                'button:has-text("Next")',
            ],
            timeout=10000,
        )

        password = page.locator(password_selector)
        await password.wait_for(state="visible", timeout=60000)
        await page.screenshot(
            path="data/zoom-debug/before_password.png",
            full_page=True,
        )
        await password.fill(self._config.bot_password)

        await self._click_first_available(
            page,
            [
                'button[type="submit"]',
                'button:has-text("Sign In")',
            ],
            timeout=10000,
        )

    def _has_real_bot_credentials(self) -> bool:
        if not self._config:
            return False
        email = (self._config.bot_email or "").strip().lower()
        password = (self._config.bot_password or "").strip()
        if not email or not password:
            return False
        placeholder_domains = ("@example.com", "@example.org", "@example.net")
        if any(email.endswith(domain) for domain in placeholder_domains):
            return False
        placeholder_passwords = {"password", "secret", "changeme", "your_password", "bot_password"}
        return password.lower() not in placeholder_passwords

    @staticmethod
    def _build_join_url(meeting_id: str, password: Optional[str]) -> str:
        return ZoomBotService._build_join_urls(meeting_id, password)[0]

    @staticmethod
    def _build_join_urls(
        meeting_id: str,
        password: Optional[str],
        invite_url: Optional[str] = None,
    ) -> list[str]:
        meeting = re.sub(r"\D", "", meeting_id) or meeting_id
        query = f"?pwd={quote_plus(password)}" if password else ""
        urls = [
            f"https://app.zoom.us/wc/{meeting}/join{query}",
            f"https://zoom.us/wc/{meeting}/join{query}",
        ]
        if invite_url:
            urls.insert(0, invite_url)

        deduped: list[str] = []
        for url in urls:
            if url and url not in deduped:
                deduped.append(url)
        return deduped

    @staticmethod
    def _redact_url(url: str) -> str:
        return re.sub(r"([?&]pwd=)[^&]+", r"\1***", url)
   
    async def _handle_join_flow(
        self,
        page,
        display_name: str,
        password: Optional[str] = None,
        session_id: str | None = None,
    ) -> bool:
        """Handle Zoom web client join flow."""
        deadline = asyncio.get_event_loop().time() + (self._config.join_timeout_seconds if self._config else 90)
        joined_selectors = [
            '[data-testid="meeting-container"]',
            '.meeting-client',
            '.footer-button-base',
            'button[aria-label*="Leave"]',
            'button:has-text("Leave")',
            '[aria-label*="meeting controls" i]',
        ]
        waiting_room_selectors = [
            'text=/waiting room/i',
            'text=/host will let you in/i',
            'text=/please wait.*host/i',
            'text=/waiting for the host/i',
        ]
        name_selectors = [
            'input[placeholder*="name" i]',
            'input[aria-label*="name" i]',
            'input[id*="name" i]',
            'input#inputname',
            'input#input-for-name',
            'input[name="username"]',
            'input.preview-meeting-info-field-input',
        ]
        password_selectors = [
            'input[type="password"]',
            'input[placeholder*="passcode" i]',
            'input[placeholder*="password" i]',
            'input[aria-label*="passcode" i]',
            'input[aria-label*="password" i]',
            'input[id*="pwd" i]',
            'input[id*="pass" i]',
        ]
        click_selectors = [
            'button:has-text("Join from Your Browser")',
            'a:has-text("Join from Your Browser")',
            'button:has-text("Join from your browser")',
            'a:has-text("Join from your browser")',
            'button:has-text("Join from browser")',
            'a:has-text("Join from browser")',
            'button:has-text("Launch Meeting")',
            'button:has-text("Accept Cookies")',
            'button:has-text("Accept All Cookies")',
            'button:has-text("I Agree")',
            'button:has-text("Got it")',
            'button:has-text("Continue")',
            'button:has-text("Agree and Proceed")',
            'button:has-text("Join Meeting")',
            'button:has-text("Join")',
            'button[type="submit"]',
        ]
        blocking_selectors = [
            'text=/captcha/i',
            'text=/not a robot/i',
            'text=/unable to join/i',
            'text=/browser is not supported/i',
            'text=/web client.*disabled/i',
            'text=/sign in to join/i',
            'text=/meeting has ended/i',
            'text=/invalid meeting/i',
            'text=/meeting link is invalid/i',
            'text=/wrong passcode/i',
        ]
        selector_timeout_ms = 150

        last_snapshot_at = 0.0
        while asyncio.get_event_loop().time() < deadline:
            made_progress = False
            blocking_state = await self._detect_blocking_state(page)
            if blocking_state:
                await self._log_page_snapshot(page, f"blocked-{blocking_state}")
                raise ZoomJoinBlockedError(blocking_state)
            for selector in joined_selectors:
                if await self._query_selector_in_page_or_frames(page, selector):
                    logger.info("[ZOOM STEP] Waiting room or meeting detected")
                    if session_id:
                        await self._save_debug_step(page, session_id, "07_meeting_joined")
                    return True
            for selector in waiting_room_selectors:
                if await self._query_selector_in_page_or_frames(page, selector):
                    logger.info("[ZOOM STEP] Waiting room or meeting detected")
                    if session_id:
                        await self._save_debug_step(page, session_id, "07_waiting_room")
                    return True
            for selector in blocking_selectors:
                if await self._query_selector_in_page_or_frames(page, selector):
                    await self._log_page_snapshot(page, f"blocked-{selector}")
                    raise ZoomJoinBlockedError(selector)

            if await self._fill_first_available(page, name_selectors, display_name, timeout=selector_timeout_ms):
                logger.info("[ZOOM STEP] Name filled")
                if session_id:
                    await self._save_debug_step(page, session_id, "03_name_entered")
                made_progress = True
            if password and await self._fill_first_available(page, password_selectors, password, timeout=selector_timeout_ms):
                logger.info("Zoom join flow filled passcode")
                made_progress = True
            if await self._handle_media_permission_dialog(page, session_id=session_id, timeout=selector_timeout_ms):
                logger.info("[ZOOM STEP] Continue-without-media clicked")
                if session_id:
                    await self._save_debug_step(page, session_id, "06_after_continue")
                await asyncio.sleep(0.5)
                continue
            if await self._click_first_available(page, click_selectors, timeout=selector_timeout_ms):
                logger.info("[ZOOM STEP] Final Join clicked")
                if session_id:
                    await self._save_debug_step(page, session_id, "04_join_clicked")
                await asyncio.sleep(0.5)
                continue

            now = asyncio.get_event_loop().time()
            if now - last_snapshot_at > 10:
                await self._log_page_snapshot(page, "join-flow-progress")
                last_snapshot_at = now

            await asyncio.sleep(0.75 if made_progress else 1.5)

        if session_id:
            await self._save_debug_artifacts(page, session_id, "join-flow-timeout")
        else:
            await self._log_page_snapshot(page, "join-flow-timeout")
        logger.warning("Zoom join flow timed out before meeting UI was detected")
        return False

    async def _handle_media_permission_dialog(
        self,
        page,
        session_id: str | None = None,
        timeout: int = 500,
    ) -> bool:
        """Choose Zoom's no-microphone/no-camera path whenever it appears."""
        pattern = re.compile(
            r"continue\s+without\s+(?:microphone|audio)(?:\s*(?:and|&)\s*(?:camera|video))?|join\s+without\s+audio",
            re.IGNORECASE,
        )
        for target, frame_url in self._iter_page_and_frames(page):
            clicked = await self._click_media_control_in_target(target, frame_url, pattern, timeout)
            if clicked:
                logger.info("[ZOOM STEP] Permission dialog found")
                if session_id:
                    await self._save_debug_step(page, session_id, "05_permission_dialog")
                return True
        logger.debug("Permission dialog not currently visible in main page or iframes")
        return False

    def _iter_page_and_frames(self, page) -> list[tuple[Any, str]]:
        targets: list[tuple[Any, str]] = [(page, "main")]
        for frame in getattr(page, "frames", []):
            if frame == getattr(page, "main_frame", None):
                continue
            targets.append((frame, self._redact_url(frame.url or frame.name or "iframe")))
        return targets

    async def _click_media_control_in_target(
        self,
        target,
        frame_url: str,
        pattern: Pattern[str],
        timeout: int,
    ) -> bool:
        try:
            await target.get_by_role("button", name=pattern).first.click(timeout=timeout)
            logger.info(
                "[ZOOM STEP] Continue-without-media clicked via role locator frame=%s",
                frame_url,
            )
            return True
        except Exception as e:
            logger.debug("Permission role locator miss frame=%s error=%s", frame_url, e)

        try:
            handle = await target.get_by_text(pattern).first.element_handle(timeout=timeout)
            if handle:
                clicked = await handle.evaluate(
                    """
                    (node) => {
                        const clickable = node.closest(
                            'button,[role="button"],a,[tabindex],.pepc-permission-dialog__footer-button,.zm-btn'
                        ) || node;
                        clickable.click();
                        return {
                            tagName: clickable.tagName,
                            role: clickable.getAttribute('role') || '',
                            className: clickable.getAttribute('class') || '',
                            text: (clickable.innerText || clickable.textContent || '').replace(/\\s+/g, ' ').trim(),
                        };
                    }
                    """
                )
                logger.info(
                    "[ZOOM STEP] Continue-without-media clicked via text ancestor frame=%s element=%s",
                    frame_url,
                    json.dumps(clicked, ensure_ascii=True),
                )
                return True
        except Exception as e:
            logger.debug("Permission text locator miss frame=%s error=%s", frame_url, e)

        try:
            clicked = await target.evaluate(
                """
                () => {
                    const pattern = /continue\\s+without\\s+(?:microphone|audio)(?:\\s*(?:and|&)\\s*(?:camera|video))?|join\\s+without\\s+audio/i;
                    const visible = (el) => {
                        const style = window.getComputedStyle(el);
                        const rect = el.getBoundingClientRect();
                        return style.visibility !== 'hidden'
                            && style.display !== 'none'
                            && rect.width > 0
                            && rect.height > 0;
                    };
                    const candidates = Array.from(document.querySelectorAll(
                        'button,[role="button"],a,[tabindex],span,div'
                    ));
                    for (const el of candidates) {
                        const text = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                        if (!text || !pattern.test(text) || !visible(el)) continue;
                        const clickable = el.closest(
                            'button,[role="button"],a,[tabindex],.pepc-permission-dialog__footer-button,.zm-btn'
                        ) || el;
                        clickable.click();
                        return {
                            tagName: clickable.tagName,
                            role: clickable.getAttribute('role') || '',
                            className: clickable.getAttribute('class') || '',
                            text: (clickable.innerText || clickable.textContent || '').replace(/\\s+/g, ' ').trim(),
                        };
                    }
                    return null;
                }
                """
            )
            if clicked:
                logger.info(
                    "[ZOOM STEP] Continue-without-media clicked via DOM scan frame=%s element=%s",
                    frame_url,
                    json.dumps(clicked, ensure_ascii=True),
                )
                return True
        except Exception as e:
            logger.debug("Permission DOM scan miss frame=%s error=%s", frame_url, e)

        return False

    async def _click_first_available(self, page, selectors: list[str], timeout: int = 10000) -> bool:
        for selector in selectors:
            try:
                logger.debug("Playwright action starting: wait_for_selector before click: %s", selector)
                element, frame_url = await self._wait_for_selector_in_page_or_frames(page, selector, timeout=timeout)
                if element:
                    logger.debug("Playwright action completed: selector available for click: %s frame=%s", selector, frame_url)
                    await element.click()
                    return True
            except Exception as e:
                logger.debug("Playwright selector not available for click: %s error=%s", selector, e)
                continue
        return False

    async def _fill_first_available(self, page, selectors: list[str], value: str, timeout: int = 10000) -> bool:
        for selector in selectors:
            try:
                logger.debug("Playwright action starting: wait_for_selector before fill: %s", selector)
                element, frame_url = await self._wait_for_selector_in_page_or_frames(page, selector, timeout=timeout)
                if element:
                    logger.debug("Playwright action completed: selector available for fill: %s frame=%s", selector, frame_url)
                    current_value = await element.input_value()
                    if current_value != value:
                        await element.fill(value)
                    return True
            except Exception as e:
                logger.debug("Playwright selector not available for fill: %s error=%s", selector, e)
                continue
        return False

    async def _wait_for_selector_in_page_or_frames(self, page, selector: str, timeout: int = 10000):
        try:
            element = await page.wait_for_selector(selector, timeout=timeout)
            return element, "main"
        except Exception as main_error:
            last_error = main_error

        for frame in getattr(page, "frames", []):
            if frame == getattr(page, "main_frame", None):
                continue
            try:
                element = await frame.wait_for_selector(selector, timeout=timeout)
                return element, frame.url
            except Exception as frame_error:
                last_error = frame_error

        raise last_error

    async def _query_selector_in_page_or_frames(self, page, selector: str):
        element = await page.query_selector(selector)
        if element:
            return element
        for frame in getattr(page, "frames", []):
            if frame == getattr(page, "main_frame", None):
                continue
            try:
                element = await frame.query_selector(selector)
                if element:
                    logger.debug("Selector found inside iframe: %s frame=%s", selector, frame.url)
                    return element
            except Exception:
                continue
        return None

    async def _detect_blocking_state(self, page) -> str | None:
        patterns = {
            "captcha": r"captcha|not a robot",
            "unable_to_join": r"unable to join",
            "unsupported_browser": r"browser is not supported",
            "web_client_disabled": r"web client.*disabled",
            "signin_required": r"sign in to join",
            "meeting_ended": r"meeting has ended",
            "invalid_meeting": r"invalid meeting|meeting link is invalid",
            "removed_by_host": r"unable to rejoin.*previously removed by the host|you (?:have been|were) removed from (?:this )?(?:meeting|webinar) by the host",
            "wrong_passcode": r"wrong passcode|incorrect passcode",
        }
        text_by_frame = await self._collect_visible_text_by_frame(page)
        for frame_label, text in text_by_frame:
            for name, pattern in patterns.items():
                if re.search(pattern, text, re.IGNORECASE):
                    logger.info("Blocking Zoom state detected: %s frame=%s", name, frame_label)
                    return name
        return None

    async def _collect_visible_text_by_frame(self, page) -> list[tuple[str, str]]:
        frames = getattr(page, "frames", None)
        if not frames:
            try:
                text = await page.evaluate("(document.body ? document.body.innerText : '')")
                return [("main", text or "")]
            except Exception:
                return []

        results: list[tuple[str, str]] = []
        for index, frame in enumerate(frames):
            try:
                text = await frame.evaluate("(document.body ? document.body.innerText : '')")
                label = "main" if frame == getattr(page, "main_frame", None) else (frame.url or frame.name or f"frame-{index}")
                results.append((self._redact_url(label), text or ""))
            except Exception as e:
                logger.info("Could not collect text for frame %s: %s", index, e)
        return results

    async def _log_page_snapshot(self, page, label: str) -> None:
        """Log enough page state to understand where Zoom automation is stuck."""
        try:
            state = await page.evaluate(
                """
                () => {
                    const visibleText = (el) => {
                        const style = window.getComputedStyle(el);
                        if (style.visibility === 'hidden' || style.display === 'none') return '';
                        const rect = el.getBoundingClientRect();
                        if (!rect.width || !rect.height) return '';
                        return (el.innerText || el.textContent || el.value || '').trim();
                    };
                    return {
                        title: document.title,
                        url: window.location.href,
                        buttons: Array.from(document.querySelectorAll('button,a[role="button"],a,input[type="button"],input[type="submit"]'))
                            .map(visibleText)
                            .filter(Boolean)
                            .slice(0, 20),
                        dialogs: Array.from(document.querySelectorAll('[role="dialog"], dialog, .ReactModal__Content, .zm-modal, .modal, [aria-modal="true"]'))
                            .map(visibleText)
                            .filter(Boolean)
                            .slice(0, 20),
                        inputs: Array.from(document.querySelectorAll('input,textarea'))
                            .map((el) => ({
                                type: el.getAttribute('type') || '',
                                name: el.getAttribute('name') || '',
                                id: el.id || '',
                                placeholder: el.getAttribute('placeholder') || '',
                                ariaLabel: el.getAttribute('aria-label') || '',
                                value: el.value ? '[set]' : '',
                            }))
                            .slice(0, 20),
                        bodyText: (document.body ? document.body.innerText : '')
                            .replace(/\\s+/g, ' ')
                            .trim()
                            .slice(0, 500),
                    };
                }
                """
            )
            state["url"] = self._redact_url(state.get("url", ""))
            state["frames"] = [
                {
                    "name": frame.name,
                    "url": self._redact_url(frame.url),
                }
                for frame in page.frames
            ]
            state["frame_snapshots"] = await self._collect_frame_snapshots(page)
            state["permission_dialog_locations"] = await self._find_permission_dialog_locations(page)
            logger.info("Zoom page snapshot %s: %s", label, json.dumps(state, ensure_ascii=True))
        except Exception as e:
            logger.warning("Could not capture Zoom page snapshot %s: %s", label, e)

    async def _collect_frame_snapshots(self, page) -> list[dict[str, Any]]:
        snapshots: list[dict[str, Any]] = []
        for frame in page.frames:
            try:
                frame_state = await frame.evaluate(
                    """
                    () => {
                        const visibleText = (el) => {
                            const style = window.getComputedStyle(el);
                            if (style.visibility === 'hidden' || style.display === 'none') return '';
                            const rect = el.getBoundingClientRect();
                            if (!rect.width || !rect.height) return '';
                            return (el.innerText || el.textContent || el.value || '').trim();
                        };
                        return {
                            buttons: Array.from(document.querySelectorAll('button,a[role="button"],a,input[type="button"],input[type="submit"]'))
                                .map(visibleText)
                                .filter(Boolean)
                                .slice(0, 20),
                            dialogs: Array.from(document.querySelectorAll('[role="dialog"], dialog, .ReactModal__Content, .zm-modal, .modal, [aria-modal="true"]'))
                                .map(visibleText)
                                .filter(Boolean)
                                .slice(0, 10),
                            bodyText: (document.body ? document.body.innerText : '')
                                .replace(/\\s+/g, ' ')
                                .trim()
                                .slice(0, 300),
                        };
                    }
                    """
                )
                frame_state["name"] = frame.name
                frame_state["url"] = self._redact_url(frame.url)
                snapshots.append(frame_state)
            except Exception as e:
                snapshots.append(
                    {
                        "name": frame.name,
                        "url": self._redact_url(frame.url),
                        "error": str(e),
                    }
                )
        return snapshots

    async def _find_permission_dialog_locations(self, page) -> list[dict[str, str]]:
        selectors = [
            'button:has-text("Continue without microphone and camera")',
            'button:has-text("Continue without microphone & camera")',
            'button:has-text("Continue without microphone and video")',
            'button:has-text("Continue without audio and video")',
            'text=/continue without.*(microphone|audio).*(camera|video)/i',
        ]
        locations: list[dict[str, str]] = []
        targets = [("main", page.main_frame)] + [
            (frame.url or frame.name or "iframe", frame)
            for frame in page.frames
            if frame != page.main_frame
        ]
        for location, frame in targets:
            for selector in selectors:
                try:
                    if await frame.query_selector(selector):
                        locations.append({"location": location, "selector": selector})
                except Exception:
                    continue
        return locations

    async def _save_debug_step(
        self,
        page,
        session_id: str,
        label: str,
        *,
        screenshot: bool = True,
        html: bool = False,
    ) -> None:
        try:
            debug_dir = self._resolve_writable_path(
                self._config.debug_dir if self._config else "data/zoom-debug",
                "zoom-debug",
            ) / session_id
            debug_dir.mkdir(parents=True, exist_ok=True)
            safe_label = re.sub(r"[^a-zA-Z0-9_.-]+", "-", label).strip("-")
            await self._log_page_snapshot(page, safe_label)
            if screenshot:
                path = debug_dir / f"{safe_label}.png"
                logger.info("Playwright debug screenshot starting: %s", path)
                await page.screenshot(path=str(path), full_page=True)
                logger.info("Playwright debug screenshot saved: %s", path)
            if html:
                path = debug_dir / f"{safe_label}.html"
                path.write_text(await page.content(), encoding="utf-8")
                logger.info("Playwright debug HTML saved: %s", path)
        except Exception as e:
            logger.warning("Could not save Playwright debug step %s: %s", label, e)

    async def _save_debug_artifacts(self, page, session_id: str, label: str) -> None:
        """Persist a screenshot and HTML page dump for failed joins."""
        try:
            debug_dir = self._resolve_writable_path(
                self._config.debug_dir if self._config else "data/zoom-debug",
                "zoom-debug",
            ) / session_id
            debug_dir.mkdir(parents=True, exist_ok=True)
            safe_label = re.sub(r"[^a-zA-Z0-9_.-]+", "-", label).strip("-")
            prefix = debug_dir / safe_label
            await self._log_page_snapshot(page, label)
            await page.screenshot(path=str(prefix.with_suffix(".png")), full_page=True)
            html = await page.content()
            prefix.with_suffix(".html").write_text(html, encoding="utf-8")
            logger.info("Saved Zoom debug artifacts: %s.png and %s.html", prefix, prefix)
        except Exception as e:
            logger.warning("Could not save Zoom debug artifacts for %s: %s", label, e)

    async def _verify_joined(self, page, display_name: str, session_id: str | None = None) -> None:
        """Only succeed after Zoom meeting UI is visible and no failure banner is present."""
        failure_selectors = [
            'text=/invalid meeting/i',
            'text=/meeting has ended/i',
            'text=/unable to join/i',
            'text=/wrong passcode/i',
            'text=/unable to rejoin.*removed by the host/i',
            'text=/previously removed by the host/i',
            'text=/you (?:have been|were) removed(?: from (?:this )?(?:meeting|webinar))?/i',
            'text=/web client.*disabled/i',
            'text=/sign in to join/i',
            'text=/captcha/i',
            'text=/not a robot/i',
        ]
        waiting_room_selectors = [
            'text=/waiting room/i',
            'text=/host will let you in/i',
            'text=/please wait.*host/i',
            'text=/waiting for the host/i',
        ]
        deadline = asyncio.get_event_loop().time() + (self._config.join_timeout_seconds if self._config else 90)
        last_snapshot_at = 0.0
        while asyncio.get_event_loop().time() < deadline:
            blocking_state = await self._detect_blocking_state(page)
            if blocking_state:
                await self._log_page_snapshot(page, f"verify-failed-{blocking_state}")
                raise ZoomJoinBlockedError(blocking_state)
            for selector in failure_selectors:
                if await self._query_selector_in_page_or_frames(page, selector):
                    await self._log_page_snapshot(page, f"verify-failed-{selector}")
                    raise RuntimeError(f"Zoom join failed: {selector}")
            for selector in waiting_room_selectors:
                if await self._query_selector_in_page_or_frames(page, selector):
                    logger.info("[ZOOM STEP] Waiting room or meeting detected")
                    if session_id:
                        await self._save_debug_step(page, session_id, "07_waiting_room")
                    logger.info("[ZOOM STEP] Bot verified")
                    return
            joined = await self._query_selector_in_page_or_frames(
                page,
                '[data-testid="meeting-container"], .meeting-client, .footer-button-base, button[aria-label*="Leave"], button:has-text("Leave"), [aria-label*="meeting controls" i]'
            )
            if joined:
                await self._handle_media_permission_dialog(page, session_id=session_id)
                if session_id:
                    await self._save_debug_step(page, session_id, "07_meeting_joined")
                logger.info("[ZOOM STEP] Bot verified")
                return
            now = asyncio.get_event_loop().time()
            if now - last_snapshot_at > 10:
                await self._log_page_snapshot(page, "verify-progress")
                last_snapshot_at = now
            await asyncio.sleep(1)
        if session_id:
            await self._save_debug_artifacts(page, session_id, "verify-timeout")
        else:
            await self._log_page_snapshot(page, "verify-timeout")
        raise RuntimeError(f"Zoom did not confirm bot participant '{display_name}' joined")
 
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
                if session.transcript_segments == 1:
                    logger.info("[AUDIO STEP] First transcript received")
                logger.info(
                    "Deepgram transcript received for bot_session=%s interview_session=%s seq=%s speaker=%s chars=%s",
                    session.session_id,
                    session.interview_session_id,
                    chunk.sequence_no,
                    chunk.speaker,
                    len(chunk.text),
                )
               
                # Call external callback if set
                if self._on_transcript_callback:
                    result = self._on_transcript_callback(session.interview_session_id, chunk)
                    if asyncio.iscoroutine(result):
                        await result
                    logger.info(
                        "Transcript chunk sent to backend transcript endpoint for interview_session=%s seq=%s",
                        session.interview_session_id,
                        chunk.sequence_no,
                    )
                else:
                    logger.warning(
                        "No transcript callback registered for bot_session=%s; chunk seq=%s was not forwarded",
                        session.session_id,
                        chunk.sequence_no,
                    )
           
            transcript_session_id = session.interview_session_id or session.session_id
            session.stt_session_id = transcript_session_id

            # Start Deepgram with the interview session id so transcript,
            # diarization, websocket events, and persistence share one id.
            await stt_service.start_session(
                session_id=transcript_session_id,
                on_transcript=on_transcript
            )
            logger.info(
                "Audio capture start: STT session ready for bot_session=%s interview_session=%s stt_session=%s",
                session.session_id,
                session.interview_session_id,
                transcript_session_id,
            )

            await self._join_computer_audio(session)
           
            # Inject audio capture script into page
            await self._inject_audio_capture(session)
           
            logger.info(f"Audio capture started for session {session.session_id}")
            if session.page:
                await self._wait_for_audio_source(session, timeout_seconds=30)
           
        except Exception as e:
            logger.error(f"Audio capture error: {e}")
            session.audio_capture_failed = True
 
    @staticmethod
    def _audio_capture_script() -> str:
        """Install a browser-side audio tap for Zoom media streams."""
        return """
        (() => {
            if (window.__zoomBotAudioCaptureInstalled) {
                if (window.__zoomBotScanAudioElements) window.__zoomBotScanAudioElements();
                return true;
            }
            window.__zoomBotAudioCaptureInstalled = true;
            window.capturedAudioData = window.capturedAudioData || [];
            window.zoomBotAudioStats = window.zoomBotAudioStats || {
                attachedSources: 0,
                chunksQueued: 0,
                lastSource: "",
                lastChunkAt: null,
                remoteAudioTracks: [],
                peerConnectionCount: 0,
                errors: [],
            };
            window.zoomBotPeerConnections = window.zoomBotPeerConnections || [];
            const attachedTracks = new WeakSet();
            const attachedElements = new WeakSet();
            const tappedAudioNodes = new WeakSet();
            let connectPatchActive = false;

            const recordError = (message) => {
                window.zoomBotAudioStats.errors.push(String(message).slice(0, 200));
                if (window.zoomBotAudioStats.errors.length > 10) {
                    window.zoomBotAudioStats.errors.shift();
                }
            };

            const getContext = () => {
                const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
                if (!AudioContextCtor) return null;
                if (!window.zoomBotAudioContext) {
                    window.zoomBotAudioContext = new AudioContextCtor({ sampleRate: 16000 });
                }
                if (window.zoomBotAudioContext.state === "suspended") {
                    window.zoomBotAudioContext.resume().catch(() => {});
                }
                return window.zoomBotAudioContext;
            };

            const downsampleTo16k = (inputData, inputSampleRate) => {
                const sourceRate = inputSampleRate || 16000;
                if (sourceRate === 16000) return inputData;
                const ratio = sourceRate / 16000;
                const outputLength = Math.max(1, Math.floor(inputData.length / ratio));
                const output = new Float32Array(outputLength);
                for (let i = 0; i < outputLength; i++) {
                    const start = Math.floor(i * ratio);
                    const end = Math.min(inputData.length, Math.floor((i + 1) * ratio));
                    let sum = 0;
                    let count = 0;
                    for (let j = start; j < end; j++) {
                        sum += inputData[j];
                        count += 1;
                    }
                    output[i] = count ? sum / count : inputData[start] || 0;
                }
                return output;
            };

            const enqueuePcm = (inputData, inputSampleRate) => {
                const samples = downsampleTo16k(inputData, inputSampleRate);
                const pcmData = new Int16Array(samples.length);
                for (let i = 0; i < samples.length; i++) {
                    const s = Math.max(-1, Math.min(1, samples[i]));
                    pcmData[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
                }
                window.capturedAudioData.push(Array.from(new Uint8Array(pcmData.buffer)));
                window.zoomBotAudioStats.chunksQueued += 1;
                window.zoomBotAudioStats.lastChunkAt = new Date().toISOString();
                if (window.capturedAudioData.length > 400) {
                    window.capturedAudioData.splice(0, window.capturedAudioData.length - 400);
                }
            };

            const tapAudioNode = (node, sourceName) => {
                try {
                    if (!node || tappedAudioNodes.has(node) || !node.context) return false;
                    const context = node.context;
                    const processor = context.createScriptProcessor(4096, 1, 1);
                    processor.onaudioprocess = (event) => enqueuePcm(
                        event.inputBuffer.getChannelData(0),
                        event.inputBuffer.sampleRate || context.sampleRate
                    );
                    tappedAudioNodes.add(node);
                    window.zoomBotAudioStats.attachedSources += 1;
                    window.zoomBotAudioStats.lastSource = sourceName;
                    window.zoomBotAudioStats.webAudioTaps = (window.zoomBotAudioStats.webAudioTaps || 0) + 1;
                    window.zoomBotAudioStats.lastSampleRate = context.sampleRate;
                    connectPatchActive = true;
                    node.connect(processor);
                    processor.connect(context.destination);
                    connectPatchActive = false;
                    console.info("[AUDIO STEP] Remote audio source detected", sourceName, "webaudio");
                    return true;
                } catch (error) {
                    connectPatchActive = false;
                    recordError(error && error.message ? error.message : error);
                    return false;
                }
            };

            const patchAudioNodeConnect = () => {
                try {
                    if (!window.AudioNode || window.AudioNode.prototype.__zoomBotConnectPatched) return;
                    const originalConnect = window.AudioNode.prototype.connect;
                    window.AudioNode.prototype.connect = function(destination, ...args) {
                        const result = originalConnect.call(this, destination, ...args);
                        try {
                            const destinationName = destination && destination.constructor ? destination.constructor.name : "";
                            if (!connectPatchActive && destinationName === "AudioDestinationNode") {
                                tapAudioNode(this, "webaudio-destination");
                            }
                        } catch (error) {
                            recordError(error && error.message ? error.message : error);
                        }
                        return result;
                    };
                    window.AudioNode.prototype.__zoomBotConnectPatched = true;
                } catch (error) {
                    recordError(error && error.message ? error.message : error);
                }
            };

            const attachStream = (stream, sourceName) => {
                try {
                    if (!stream || !stream.getAudioTracks) return false;
                    const tracks = stream.getAudioTracks().filter((track) => track && !attachedTracks.has(track));
                    if (!tracks.length) return false;
                    tracks.forEach((track) => attachedTracks.add(track));
                    const context = getContext();
                    if (!context) return false;
                    const audioStream = new MediaStream(tracks);
                    const source = context.createMediaStreamSource(audioStream);
                    const processor = context.createScriptProcessor(4096, 1, 1);
                    processor.onaudioprocess = (event) => enqueuePcm(
                        event.inputBuffer.getChannelData(0),
                        event.inputBuffer.sampleRate || context.sampleRate
                    );
                    source.connect(processor);
                    processor.connect(context.destination);
                    window.zoomBotAudioStats.attachedSources += tracks.length;
                    window.zoomBotAudioStats.lastSource = sourceName;
                    window.zoomBotAudioStats.lastSampleRate = context.sampleRate;
                    window.zoomBotAudioStats.remoteAudioTracks = tracks.map((track) => ({
                        id: track.id,
                        kind: track.kind,
                        label: track.label,
                        enabled: track.enabled,
                        muted: track.muted,
                        readyState: track.readyState,
                    }));
                    console.info("[AUDIO STEP] Remote audio source detected", sourceName, tracks.length);
                    return true;
                } catch (error) {
                    recordError(error && error.message ? error.message : error);
                    return false;
                }
            };

            patchAudioNodeConnect();
            window.__zoomBotAttachAudioStream = attachStream;
            window.__zoomBotScanAudioElements = () => {
                document.querySelectorAll("audio, video").forEach((element) => {
                    try {
                        if (attachedElements.has(element)) return;
                        const stream = element.srcObject || (element.captureStream ? element.captureStream() : null);
                        if (attachStream(stream, element.tagName.toLowerCase())) {
                            attachedElements.add(element);
                        }
                    } catch (error) {
                        recordError(error && error.message ? error.message : error);
                    }
                });
            };

            const NativeRTCPeerConnection = window.RTCPeerConnection || window.webkitRTCPeerConnection;
            if (NativeRTCPeerConnection && !NativeRTCPeerConnection.__zoomBotWrapped) {
                const WrappedRTCPeerConnection = function(...args) {
                    const pc = new NativeRTCPeerConnection(...args);
                    window.zoomBotPeerConnections.push(pc);
                    window.zoomBotAudioStats.peerConnectionCount = window.zoomBotPeerConnections.length;
                    pc.addEventListener("track", (event) => {
                        if (event.track && event.track.kind === "audio") {
                            const stream = event.streams && event.streams[0]
                                ? event.streams[0]
                                : new MediaStream([event.track]);
                            attachStream(stream, "rtc-track");
                        }
                    });
                    return pc;
                };
                WrappedRTCPeerConnection.prototype = NativeRTCPeerConnection.prototype;
                Object.setPrototypeOf(WrappedRTCPeerConnection, NativeRTCPeerConnection);
                WrappedRTCPeerConnection.__zoomBotWrapped = true;
                window.RTCPeerConnection = WrappedRTCPeerConnection;
                if (window.webkitRTCPeerConnection) {
                    window.webkitRTCPeerConnection = WrappedRTCPeerConnection;
                }
            }

            window.__zoomBotCollectMediaDiagnostics = () => {
                const describeTrack = (track) => track ? ({
                    id: track.id,
                    kind: track.kind,
                    label: track.label,
                    enabled: track.enabled,
                    muted: track.muted,
                    readyState: track.readyState,
                }) : null;
                const mediaElements = Array.from(document.querySelectorAll("audio, video")).map((element, index) => {
                    const stream = element.srcObject || null;
                    return {
                        index,
                        tagName: element.tagName,
                        id: element.id || "",
                        className: element.className || "",
                        paused: element.paused,
                        muted: element.muted,
                        volume: element.volume,
                        hasSrcObject: Boolean(stream),
                        audioTracks: stream && stream.getAudioTracks ? stream.getAudioTracks().map(describeTrack) : [],
                        videoTracks: stream && stream.getVideoTracks ? stream.getVideoTracks().map(describeTrack) : [],
                    };
                });
                const peerConnections = (window.zoomBotPeerConnections || []).map((pc, index) => {
                    let receivers = [];
                    try {
                        receivers = pc.getReceivers().map((receiver) => ({
                            track: describeTrack(receiver.track),
                        }));
                    } catch (error) {
                        receivers = [{ error: String(error) }];
                    }
                    return {
                        index,
                        connectionState: pc.connectionState,
                        iceConnectionState: pc.iceConnectionState,
                        signalingState: pc.signalingState,
                        receivers,
                    };
                });
                return {
                    stats: window.zoomBotAudioStats,
                    mediaElements,
                    peerConnections,
                };
            };

            window.__zoomBotScanAudioElements();
            if (!window.zoomBotAudioObserver && document.body) {
                window.zoomBotAudioObserver = new MutationObserver(() => window.__zoomBotScanAudioElements());
                window.zoomBotAudioObserver.observe(document.body, { childList: true, subtree: true });
            }
            return true;
        })()
        """

    async def _inject_audio_capture(self, session: BotSession) -> None:
        """Inject JavaScript to capture audio from the meeting."""
        try:
            attached_targets = 0
            for target, frame_url in self._iter_page_and_frames(session.page):
                try:
                    installed = await target.evaluate(self._audio_capture_script())
                    if installed:
                        attached_targets += 1
                        logger.info(
                            "Audio capture hook installed for bot_session=%s frame=%s",
                            session.session_id,
                            frame_url,
                        )
                except Exception as frame_error:
                    logger.debug(
                        "Audio capture hook skipped for bot_session=%s frame=%s error=%s",
                        session.session_id,
                        frame_url,
                        frame_error,
                    )
           
            # Start polling for audio data
            session.audio_poll_task = asyncio.create_task(self._poll_audio_data(session))
            stats = await self._get_audio_capture_stats(session)
            logger.info(
                "Audio capture polling started for bot_session=%s targets=%s stats=%s",
                session.session_id,
                attached_targets,
                stats,
            )
           
        except Exception as e:
            logger.error(f"Failed to inject audio capture: {e}")

    async def _get_audio_capture_stats(self, session: BotSession) -> dict[str, Any]:
        try:
            return await session.page.evaluate(
                "window.zoomBotAudioStats || { attachedSources: 0, chunksQueued: 0, errors: ['capture stats unavailable'] }"
            )
        except Exception as e:
            return {"error": str(e)}

    async def _join_computer_audio(self, session: BotSession) -> bool:
        """Connect receive-side computer audio without enabling the bot microphone."""
        page = session.page
        if page is None:
            return False

        join_audio_patterns = [
            r"^audio$",
            r"^join audio$",
            r"^join audio by computer$",
            r"^join with computer audio$",
            r"^computer audio$",
            r"^join computer audio$",
        ]
        connected_patterns = [
            r"mute",
            r"unmute",
            r"leave audio",
            r"audio settings",
        ]

        try:
            if await self._audio_ui_connected(page, connected_patterns) and not await self._audio_join_button_visible(page):
                await self._ensure_bot_microphone_muted(page)
                logger.info("[AUDIO STEP] Computer audio connected")
                return True

            clicked_any = False
            for _ in range(3):
                if await self._click_audio_control(page, join_audio_patterns, timeout=600):
                    clicked_any = True
                    logger.info("[AUDIO STEP] Join Audio control detected")
                    logger.info("[AUDIO STEP] Joining computer audio")
                    await asyncio.sleep(0.4)
                    await self._handle_audio_continue_without_microphone_dialog(page)
                    await asyncio.sleep(0.8)
                    continue
                break

            for _ in range(8):
                diagnostics = await self._collect_media_diagnostics(page)
                logger.info("Zoom media diagnostics after audio join: %s", json.dumps(diagnostics, default=str)[:3000])
                if await self._audio_ui_connected(page, connected_patterns):
                    await self._ensure_bot_microphone_muted(page)
                    logger.info("[AUDIO STEP] Computer audio connected")
                    return True
                if clicked_any and not await self._audio_join_button_visible(page):
                    await self._ensure_bot_microphone_muted(page)
                    logger.info("[AUDIO STEP] Computer audio connected")
                    return True
                await asyncio.sleep(1)

            logger.warning("Computer audio did not show connected UI after join attempts")
            return False
        except Exception as e:
            logger.warning("Computer audio join failed for bot_session=%s: %s", session.session_id, e)
            return False

    async def _ensure_bot_microphone_muted(self, page) -> bool:
        """Mute Zoom if it exposes a live fake-microphone control."""
        for target, frame_url in self._iter_page_and_frames(page):
            try:
                locator = target.get_by_role("button", name=re.compile(r"^mute(?: my audio)?$", re.IGNORECASE)).first
                await locator.click(timeout=500)
                logger.info("[AUDIO STEP] Bot microphone muted frame=%s", frame_url)
                return True
            except Exception:
                logger.debug("Mute button not found by role frame=%s", frame_url)
            try:
                clicked = await target.evaluate(
                    """
                    () => {
                        const visible = (element) => {
                            const style = window.getComputedStyle(element);
                            const rect = element.getBoundingClientRect();
                            return style.visibility !== 'hidden' && style.display !== 'none' && rect.width && rect.height;
                        };
                        const candidates = Array.from(document.querySelectorAll('button,[role="button"]'));
                        for (const candidate of candidates) {
                            if (!visible(candidate)) continue;
                            const text = [
                                candidate.innerText || '',
                                candidate.textContent || '',
                                candidate.getAttribute('aria-label') || '',
                            ].join(' ').replace(/\\s+/g, ' ').trim();
                            if (/^mute( my audio)?$/i.test(text)) {
                                candidate.click();
                                return {
                                    tagName: candidate.tagName,
                                    ariaLabel: candidate.getAttribute('aria-label') || '',
                                    text: text.slice(0, 120),
                                };
                            }
                        }
                        return null;
                    }
                    """
                )
                if clicked:
                    logger.info("[AUDIO STEP] Bot microphone muted frame=%s element=%s", frame_url, clicked)
                    return True
            except Exception:
                logger.debug("Mute button not found by DOM frame=%s", frame_url)
        return False

    async def _handle_audio_continue_without_microphone_dialog(self, page) -> bool:
        """Click Zoom's post-join audio dialog while keeping the bot microphone disabled."""
        patterns = [
            r"^continue without microphone$",
            r"continue without.*microphone",
            r"continue without.*audio",
        ]
        for target, frame_url in self._iter_page_and_frames(page):
            for pattern in patterns:
                regex = re.compile(pattern, re.IGNORECASE)
                try:
                    locator = target.get_by_role("button", name=regex).first
                    await locator.click(timeout=700)
                    logger.info(
                        "[AUDIO STEP] Continue-without-microphone clicked frame=%s pattern=%s",
                        frame_url,
                        pattern,
                    )
                    return True
                except Exception:
                    logger.debug("Audio continue-without-microphone role miss frame=%s pattern=%s", frame_url, pattern)
                try:
                    locator = target.get_by_text(regex).first
                    handle = await locator.element_handle(timeout=700)
                    clicked = await handle.evaluate(
                        """
                        (element) => {
                            const clickable = element.closest('button,[role="button"],a,[tabindex],.zm-btn,.zmu-btn') || element;
                            clickable.click();
                            return {
                                tagName: clickable.tagName,
                                role: clickable.getAttribute('role') || '',
                                text: (clickable.innerText || clickable.textContent || '').trim().slice(0, 120),
                            };
                        }
                        """
                    )
                    logger.info(
                        "[AUDIO STEP] Continue-without-microphone clicked frame=%s pattern=%s element=%s",
                        frame_url,
                        pattern,
                        clicked,
                    )
                    return True
                except Exception:
                    logger.debug("Audio continue-without-microphone text miss frame=%s pattern=%s", frame_url, pattern)
                try:
                    clicked = await target.evaluate(
                        """
                        (patternSource) => {
                            const regex = new RegExp(patternSource, 'i');
                            const visible = (element) => {
                                const style = window.getComputedStyle(element);
                                const rect = element.getBoundingClientRect();
                                return style.visibility !== 'hidden' && style.display !== 'none' && rect.width && rect.height;
                            };
                            const candidates = Array.from(document.querySelectorAll(
                                'button,[role="button"],a,[tabindex],.zm-btn,.zmu-btn,.zmu-modal button,.zm-modal button'
                            ));
                            for (const candidate of candidates) {
                                if (!visible(candidate)) continue;
                                const text = [
                                    candidate.innerText || '',
                                    candidate.textContent || '',
                                    candidate.getAttribute('aria-label') || '',
                                ].join(' ').replace(/\\s+/g, ' ').trim();
                                if (regex.test(text)) {
                                    candidate.click();
                                    return {
                                        tagName: candidate.tagName,
                                        role: candidate.getAttribute('role') || '',
                                        ariaLabel: candidate.getAttribute('aria-label') || '',
                                        text: text.slice(0, 160),
                                    };
                                }
                            }
                            return null;
                        }
                        """,
                        pattern,
                    )
                    if clicked:
                        logger.info(
                            "[AUDIO STEP] Continue-without-microphone clicked frame=%s pattern=%s element=%s",
                            frame_url,
                            pattern,
                            clicked,
                        )
                        return True
                except Exception:
                    logger.debug("Audio continue-without-microphone DOM miss frame=%s pattern=%s", frame_url, pattern)
        return False

    async def _click_audio_control(self, page, patterns: list[str], timeout: int = 500) -> bool:
        for target, frame_url in self._iter_page_and_frames(page):
            for pattern in patterns:
                regex = re.compile(pattern, re.IGNORECASE)
                try:
                    locator = target.get_by_role("button", name=regex).first
                    await locator.click(timeout=timeout)
                    logger.info("Clicked audio control by role frame=%s pattern=%s", frame_url, pattern)
                    return True
                except Exception:
                    logger.debug("Audio role control miss frame=%s pattern=%s", frame_url, pattern)
                try:
                    locator = target.get_by_text(regex).first
                    handle = await locator.element_handle(timeout=timeout)
                    clicked = await handle.evaluate(
                        """
                        (element) => {
                            const clickable = element.closest('button,[role="button"],a,[tabindex],.footer-button-base__button,.zm-btn,.zmu-btn') || element;
                            clickable.click();
                            return {
                                tagName: clickable.tagName,
                                role: clickable.getAttribute('role') || '',
                                text: (clickable.innerText || clickable.textContent || '').trim().slice(0, 120),
                            };
                        }
                        """
                    )
                    logger.info("Clicked audio control by text frame=%s pattern=%s element=%s", frame_url, pattern, clicked)
                    return True
                except Exception:
                    logger.debug("Audio text control miss frame=%s pattern=%s", frame_url, pattern)
                try:
                    clicked = await target.evaluate(
                        """
                        (patternSource) => {
                            const regex = new RegExp(patternSource, 'i');
                            const visible = (element) => {
                                const style = window.getComputedStyle(element);
                                const rect = element.getBoundingClientRect();
                                return style.visibility !== 'hidden' && style.display !== 'none' && rect.width && rect.height;
                            };
                            const candidates = Array.from(document.querySelectorAll(
                                'button,[role="button"],a,[tabindex],.join-audio-container__btn,.audio-option-menu button,.footer-button-base__button'
                            ));
                            for (const candidate of candidates) {
                                if (!visible(candidate)) continue;
                                const text = [
                                    candidate.innerText || '',
                                    candidate.textContent || '',
                                    candidate.getAttribute('aria-label') || '',
                                    candidate.getAttribute('class') || '',
                                ].join(' ').replace(/\\s+/g, ' ').trim();
                                if (/\\b(un)?mute\\b/i.test(text)) continue;
                                const isAudioClass = candidate.matches('.join-audio-container__btn') ||
                                    candidate.closest('.join-audio-container__btn,.audio-option-menu');
                                if (regex.test(text) || (patternSource === '^audio$' && isAudioClass)) {
                                    candidate.click();
                                    return {
                                        tagName: candidate.tagName,
                                        role: candidate.getAttribute('role') || '',
                                        ariaLabel: candidate.getAttribute('aria-label') || '',
                                        className: candidate.getAttribute('class') || '',
                                        text: text.slice(0, 160),
                                    };
                                }
                            }
                            return null;
                        }
                        """,
                        pattern,
                    )
                    if clicked:
                        logger.info("Clicked audio control by DOM scan frame=%s pattern=%s element=%s", frame_url, pattern, clicked)
                        return True
                except Exception:
                    logger.debug("Audio DOM control miss frame=%s pattern=%s", frame_url, pattern)
        return False

    async def _audio_join_button_visible(self, page) -> bool:
        selectors = [
            'button:has-text("Join Audio")',
            '[aria-label*="join audio" i]',
            'text=/^join audio$/i',
        ]
        for target, _ in self._iter_page_and_frames(page):
            try:
                if await target.get_by_role("button", name=re.compile(r"^join audio$", re.IGNORECASE)).count():
                    return True
            except Exception:
                continue
            try:
                button_text = await target.evaluate(
                    """
                    () => Array.from(document.querySelectorAll('button,[role="button"]'))
                        .map((button) => [
                            button.innerText || '',
                            button.textContent || '',
                            button.getAttribute('aria-label') || '',
                        ].join(' ').replace(/\\s+/g, ' ').trim())
                        .some((text) => /^join audio$/i.test(text) || /join audio/i.test(text))
                    """
                )
                if button_text:
                    return True
            except Exception:
                continue
        if any([await self._query_selector_in_page_or_frames(page, selector) for selector in selectors]):
            return True
        return False

    async def _audio_ui_connected(self, page, patterns: list[str]) -> bool:
        for target, _ in self._iter_page_and_frames(page):
            for pattern in patterns:
                try:
                    count = await target.get_by_role("button", name=re.compile(pattern, re.IGNORECASE)).count()
                    if count:
                        return True
                except Exception:
                    continue
        return False

    async def _collect_media_diagnostics(self, page) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {"frames": []}
        for target, frame_url in self._iter_page_and_frames(page):
            try:
                frame_diagnostics = await target.evaluate(
                    """
                    () => {
                        if (window.__zoomBotScanAudioElements) window.__zoomBotScanAudioElements();
                        if (window.__zoomBotCollectMediaDiagnostics) {
                            return window.__zoomBotCollectMediaDiagnostics();
                        }
                        const describeTrack = (track) => track ? ({
                            id: track.id,
                            kind: track.kind,
                            label: track.label,
                            enabled: track.enabled,
                            muted: track.muted,
                            readyState: track.readyState,
                        }) : null;
                        return {
                            stats: window.zoomBotAudioStats || null,
                            mediaElements: Array.from(document.querySelectorAll('audio, video')).map((element, index) => {
                                const stream = element.srcObject || null;
                                return {
                                    index,
                                    tagName: element.tagName,
                                    hasSrcObject: Boolean(stream),
                                    audioTracks: stream && stream.getAudioTracks ? stream.getAudioTracks().map(describeTrack) : [],
                                    videoTracks: stream && stream.getVideoTracks ? stream.getVideoTracks().map(describeTrack) : [],
                                };
                            }),
                            peerConnections: [],
                        };
                    }
                    """
                )
                frame_diagnostics["frame"] = frame_url
                diagnostics["frames"].append(frame_diagnostics)
            except Exception as e:
                diagnostics["frames"].append({"frame": frame_url, "error": str(e)})
        return diagnostics

    async def _wait_for_audio_source(self, session: BotSession, timeout_seconds: int = 30) -> bool:
        deadline = asyncio.get_event_loop().time() + timeout_seconds
        logged_remote = False
        while session.is_active and asyncio.get_event_loop().time() < deadline:
            stats = await self._get_audio_capture_stats(session)
            attached = int(stats.get("attachedSources") or 0) if isinstance(stats, dict) else 0
            queued = int(stats.get("chunksQueued") or 0) if isinstance(stats, dict) else 0
            if attached > 0 and not logged_remote:
                logger.info("[AUDIO STEP] Remote audio source detected")
                logged_remote = True
            if queued > 0:
                logger.info("[AUDIO STEP] First PCM chunk captured")
                session.first_pcm_logged = True
                return True
            await asyncio.sleep(1)

        session.audio_capture_failed = True
        logger.error(
            "AUDIO_CAPTURE_FAILED bot_session=%s stats=%s diagnostics=%s",
            session.session_id,
            await self._get_audio_capture_stats(session),
            json.dumps(await self._collect_media_diagnostics(session.page), default=str)[:5000] if session.page else {},
        )
        if session.page:
            await self._save_debug_artifacts(session.page, session.session_id, "audio-capture-failed")
            debug_dir = self._resolve_writable_path(
                self._config.debug_dir if self._config else "data/zoom-debug",
                "zoom-debug",
            ) / session.session_id
            diagnostics_path = debug_dir / "audio-capture-failed-media.json"
            diagnostics_path.write_text(
                json.dumps(await self._collect_media_diagnostics(session.page), indent=2, default=str),
                encoding="utf-8",
            )
            logger.info("Saved Zoom media diagnostics: %s", diagnostics_path)
        return False
 
    async def _poll_audio_data(self, session: BotSession) -> None:
        """Poll captured audio data and send to Deepgram."""
        from stt.deepgram_client import get_stt_service
       
        stt_service = get_stt_service()
        last_idle_log_at = 0.0
       
        while session.is_active:
            try:
                # Get captured audio data from page
                audio_buffers = await session.page.evaluate("window.capturedAudioData ? window.capturedAudioData.splice(0, 10) : []")
               
                if audio_buffers:
                    if not session.first_pcm_logged:
                        logger.info("[AUDIO STEP] First PCM chunk captured")
                        session.first_pcm_logged = True
                    logger.info(
                        "Audio chunks captured for bot_session=%s batch=%s total_before_send=%s",
                        session.session_id,
                        len(audio_buffers),
                        session.audio_chunks_captured,
                    )
                    for buffer in audio_buffers:
                        # Convert back to bytes
                        audio_bytes = bytes(buffer)
                        if audio_bytes:
                            sent = await stt_service.send_audio(session.stt_session_id or session.session_id, audio_bytes)
                            if sent:
                                session.audio_chunks_captured += 1
                                if not session.first_deepgram_audio_logged:
                                    logger.info("[AUDIO STEP] First audio chunk sent to Deepgram")
                                    session.first_deepgram_audio_logged = True
                                if session.audio_chunks_captured <= 5 or session.audio_chunks_captured % 25 == 0:
                                    logger.info(
                                        "Audio chunk sent to Deepgram for bot_session=%s stt_session=%s chunks_sent=%s bytes=%s",
                                        session.session_id,
                                        session.stt_session_id or session.session_id,
                                        session.audio_chunks_captured,
                                        len(audio_bytes),
                                    )
                else:
                    now = asyncio.get_event_loop().time()
                    if now - last_idle_log_at > 10:
                        logger.info(
                            "Audio capture waiting for Zoom audio bot_session=%s stats=%s",
                            session.session_id,
                            await self._get_audio_capture_stats(session),
                        )
                        last_idle_log_at = now
               
                await asyncio.sleep(0.1)  # Poll every 100ms
               
            except Exception as e:
                logger.error(f"Error polling audio: {e}")
                await asyncio.sleep(1)

    async def _heartbeat(self, session: BotSession) -> None:
        """Detect meeting end and keep session state honest."""
        while session.is_active:
            try:
                leave_button = await session.page.query_selector('button[aria-label*="Leave"], button:has-text("Leave")')
                ended = await session.page.query_selector('text=/meeting has ended|removed from this meeting/i')
                waiting_room = await session.page.query_selector(
                    'text=/waiting room|host will let you in|please wait.*host|waiting for the host/i'
                )
                if ended or (not leave_button and not waiting_room):
                    logger.info("Zoom heartbeat detected meeting end for %s", session.session_id)
                    await self.leave_meeting(session.session_id)
                    return
                if waiting_room:
                    logger.info("Zoom heartbeat: bot is still waiting for host admission for %s", session.session_id)
            except Exception as e:
                logger.warning("Zoom heartbeat failed for %s: %s", session.session_id, e)
            await asyncio.sleep(5)
 
    async def leave_meeting(self, session_id: str) -> dict:
        """Leave the meeting and cleanup."""
        session = self._sessions.get(session_id)
        if not session:
            return {"status": "not_found", "session_id": session_id}
       
        session.is_active = False
       
        try:
            await self._cancel_session_tasks(session)

            # End Deepgram session
            from stt.deepgram_client import get_stt_service
            stt_service = get_stt_service()
            await stt_service.end_session(session.stt_session_id or session_id)
           
            leave_clicked = False
            leave_confirmed = False

            # Leave meeting via UI
            if session.page:
                try:
                    leave_clicked = await self._click_first_available(
                        session.page,
                        [
                            'button[aria-label*="Leave" i]',
                            'button:has-text("Leave")',
                            '[aria-label*="Leave"][role="button"]',
                        ],
                        timeout=500,
                    )
                    if leave_clicked:
                        await asyncio.sleep(1)
                        leave_confirmed = await self._click_first_available(
                            session.page,
                            [
                                'button:has-text("Leave Meeting")',
                                'button:has-text("Leave meeting")',
                                '[role="button"]:has-text("Leave Meeting")',
                                '[aria-label*="Leave Meeting" i]',
                            ],
                            timeout=500,
                        )
                        if not leave_confirmed:
                            leave_confirmed = await self._click_leave_confirmation_by_dom(session.page)
                        await asyncio.sleep(3)
                    else:
                        logger.warning("Leave button was not found for bot_session=%s", session_id)
                except Exception as exc:
                    logger.warning("Leave meeting UI cleanup failed for bot_session=%s: %s", session_id, exc)
           
            # Close browser
            await self._close_session_browser(session)
           
            # Clean up
            stats = {
                "session_id": session_id,
                "meeting_id": session.meeting_id,
                "audio_chunks_captured": session.audio_chunks_captured,
                "transcript_segments": session.transcript_segments,
                "duration_seconds": (datetime.now(timezone.utc) - session.started_at).total_seconds(),
                "leave_clicked": leave_clicked,
                "leave_confirmed": leave_confirmed,
            }
           
            del self._sessions[session_id]
            if session.meeting_id in self._meeting_to_session:
                del self._meeting_to_session[session.meeting_id]
           
            logger.info(f"Bot left meeting {session.meeting_id}: {stats}")
            return stats
           
        except Exception as e:
            logger.error(f"Error leaving meeting: {e}")
            return {"status": "error", "error": str(e)}

    async def _click_leave_confirmation_by_dom(self, page) -> bool:
        """Click Zoom's leave confirmation when Playwright text selectors miss it."""
        pattern = r"^leave\s+meeting$|^leave$"
        for target, frame_url in self._iter_page_and_frames(page):
            try:
                clicked = await target.evaluate(
                    """
                    (patternSource) => {
                        const regex = new RegExp(patternSource, "i");
                        const visible = (element) => {
                            const style = window.getComputedStyle(element);
                            const rect = element.getBoundingClientRect();
                            return style.visibility !== "hidden" && style.display !== "none" && rect.width > 0 && rect.height > 0;
                        };
                        const candidates = Array.from(document.querySelectorAll('button,[role="button"],a'));
                        for (const candidate of candidates) {
                            if (!visible(candidate)) continue;
                            const text = [
                                candidate.innerText || '',
                                candidate.textContent || '',
                                candidate.getAttribute('aria-label') || '',
                            ].join(' ').replace(/\\s+/g, ' ').trim();
                            if (regex.test(text)) {
                                candidate.click();
                                return text;
                            }
                        }
                        return null;
                    }
                    """,
                    pattern,
                )
                if clicked:
                    logger.info("Clicked Zoom leave confirmation by DOM frame=%s text=%s", frame_url, clicked)
                    return True
            except Exception:
                logger.debug("Leave confirmation DOM scan missed frame=%s", frame_url)
        return False

    async def end_meeting_for_all(self, session_id: str) -> dict:
        """Try to end the Zoom meeting from the bot UI, then clean up the bot."""
        session = self._sessions.get(session_id)
        if not session:
            return {"status": "not_found", "session_id": session_id}

        ended_for_all = False
        if session.page:
            try:
                await self._click_first_available(
                    session.page,
                    [
                        'button[aria-label*="End"], button:has-text("End")',
                        'button[aria-label*="Leave"], button:has-text("Leave")',
                    ],
                    timeout=3000,
                )
                await asyncio.sleep(0.8)
                ended_for_all = await self._click_first_available(
                    session.page,
                    [
                        'button:has-text("End Meeting for All")',
                        'button:has-text("End for All")',
                        'button:has-text("End Meeting")',
                    ],
                    timeout=3000,
                )
                if ended_for_all:
                    await asyncio.sleep(1)
                    logger.info("Bot ended meeting for all via Zoom UI for %s", session_id)
            except Exception as exc:
                logger.warning("Bot UI end-meeting attempt failed for %s: %s", session_id, exc)

        stats = await self.leave_meeting(session_id)
        return {"ended_for_all": ended_for_all, **stats}

    async def _cancel_session_tasks(self, session: BotSession) -> None:
        tasks = [
            task
            for task in (session.heartbeat_task, session.audio_task, session.audio_poll_task)
            if task and task is not asyncio.current_task()
        ]
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.debug("Session task ended during cleanup: %s", e)

    async def _close_session_browser(self, session: BotSession) -> None:
        await self._cancel_session_tasks(session)
        if session.context:
            await session.context.close()
            session.context = None
        if session.browser:
            await session.browser.close()
            session.browser = None
 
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
                "display_name": s.display_name,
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
                bot_email=settings.bot_email or os.environ.get("BOT_EMAIL", ""),
                bot_password=settings.bot_password or os.environ.get("BOT_PASSWORD", ""),
                bot_name=settings.bot_name or os.environ.get("BOT_NAME", "Eazy Recruit Bot"),
                deepgram_api_key=settings.deepgram_api_key,
                user_data_dir=settings.bot_user_data_dir,
                headless=settings.bot_headless,
                login_required=settings.bot_login_required,
                debug_dir=settings.bot_debug_dir,
                join_timeout_seconds=settings.bot_join_timeout_seconds,
                max_join_retries=settings.bot_max_join_retries,
            )
       
        _bot_service = ZoomBotService(config)
   
    return _bot_service
