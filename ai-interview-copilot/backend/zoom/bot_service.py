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
from re import Pattern
from urllib.parse import quote_plus
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

from models import Participant, SpeakerRole
 
logger = logging.getLogger(__name__)
 
 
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
   
    # Audio capture
    audio_stream: Optional[Any] = None
    deepgram_connection: Optional[Any] = None
    stt_session_id: Optional[str] = None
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
        user_data_dir = Path(self._config.user_data_dir if self._config else ".playwright/zoom-bot")
        user_data_dir.mkdir(parents=True, exist_ok=True)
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
                "--deny-permission-prompts",
            ],
        )
        return await self._playwright.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            headless=self._config.headless if self._config else True,
            viewport={"width": 1280, "height": 720},
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-infobars",
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--autoplay-policy=no-user-gesture-required",
                "--deny-permission-prompts",
            ],
        )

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

    async def _ensure_logged_in(self, page) -> None:
        """Optionally log into Zoom once; persistent context keeps the session."""
        if not self._config or not self._config.login_required:
            logger.info("Zoom bot login not required; joining as web guest")
            return
        if not self._config.bot_email or not self._config.bot_password:
            logger.info("BOT_EMAIL/BOT_PASSWORD not fully configured; joining as web guest")
            return

        await page.goto("https://zoom.us/profile", wait_until="domcontentloaded", timeout=30000)
        if "signin" not in page.url and "login" not in page.url:
            logger.debug("Zoom persistent session already authenticated")
            return

        await page.goto("https://zoom.us/signin", wait_until="domcontentloaded", timeout=30000)
        email_selector = 'input[name="email"], input[type="email"], input#email'
        password_selector = 'input[name="password"], input[type="password"], input#password'
        await page.wait_for_selector(email_selector, timeout=20000)
        await page.fill(email_selector, self._config.bot_email)
        await page.fill(password_selector, self._config.bot_password)
        await self._click_first_available(page, ['button[type="submit"]', 'button:has-text("Sign In")'], timeout=5000)
        await page.wait_for_load_state("domcontentloaded", timeout=30000)
        if "signin" in page.url or "login" in page.url:
            raise RuntimeError("Zoom bot login did not complete; check BOT_EMAIL/BOT_PASSWORD or MFA settings")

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
            blocking_state = await self._detect_blocking_state(page)
            if blocking_state:
                await self._log_page_snapshot(page, f"blocked-{blocking_state}")
                raise RuntimeError(f"Zoom join blocked by page state: {blocking_state}")
            for selector in blocking_selectors:
                if await self._query_selector_in_page_or_frames(page, selector):
                    await self._log_page_snapshot(page, f"blocked-{selector}")
                    raise RuntimeError(f"Zoom join blocked by page state: {selector}")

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
            debug_dir = Path(self._config.debug_dir if self._config else "data/zoom-debug") / session_id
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
            debug_dir = Path(self._config.debug_dir if self._config else "data/zoom-debug")
            debug_dir = debug_dir / session_id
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
            'text=/removed/i',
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
                raise RuntimeError(f"Zoom join failed: {blocking_state}")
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
               
                # Call external callback if set
                if self._on_transcript_callback:
                    await self._on_transcript_callback(session.interview_session_id, chunk)
           
            transcript_session_id = session.interview_session_id or session.session_id
            session.stt_session_id = transcript_session_id

            # Start Deepgram with the interview session id so transcript,
            # diarization, websocket events, and persistence share one id.
            await stt_service.start_session(
                session_id=transcript_session_id,
                on_transcript=on_transcript
            )
           
            # Inject audio capture script into page
            await self._inject_audio_capture(session)
           
            logger.info(f"Audio capture started for session {session.session_id}")
           
        except Exception as e:
            logger.error(f"Audio capture error: {e}")
            session.is_active = False
 
    async def _inject_audio_capture(self, session: BotSession) -> None:
        """Inject JavaScript to capture audio from the meeting."""
        # This script captures audio from the Web Audio API
        capture_script = """
        () => {
            const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
            if (!AudioContextCtor) return false;

            window.capturedAudioData = window.capturedAudioData || [];
            window.capturedAudioSources = window.capturedAudioSources || new WeakSet();
            window.zoomBotAudioContext = window.zoomBotAudioContext || new AudioContextCtor({ sampleRate: 16000 });

            const attachAudio = (audio) => {
                if (!audio || !audio.srcObject || window.capturedAudioSources.has(audio)) return;
                window.capturedAudioSources.add(audio);
                const source = window.zoomBotAudioContext.createMediaStreamSource(audio.srcObject);
                const processor = window.zoomBotAudioContext.createScriptProcessor(4096, 1, 1);

                processor.onaudioprocess = (event) => {
                    const inputData = event.inputBuffer.getChannelData(0);
                    const pcmData = new Int16Array(inputData.length);
                    for (let i = 0; i < inputData.length; i++) {
                        const s = Math.max(-1, Math.min(1, inputData[i]));
                        pcmData[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                    }
                    window.capturedAudioData.push(Array.from(new Uint8Array(pcmData.buffer)));
                    if (window.capturedAudioData.length > 200) {
                        window.capturedAudioData.splice(0, window.capturedAudioData.length - 200);
                    }
                };

                source.connect(processor);
                processor.connect(window.zoomBotAudioContext.destination);
            };

            document.querySelectorAll('audio').forEach(attachAudio);
            if (!window.zoomBotAudioObserver) {
                window.zoomBotAudioObserver = new MutationObserver(() => {
                    document.querySelectorAll('audio').forEach(attachAudio);
                });
                window.zoomBotAudioObserver.observe(document.body, { childList: true, subtree: true });
            }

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
                audio_buffers = await session.page.evaluate("window.capturedAudioData ? window.capturedAudioData.splice(0, 10) : []")
               
                if audio_buffers:
                    for buffer in audio_buffers:
                        # Convert back to bytes
                        audio_bytes = bytes(buffer)
                        if audio_bytes:
                            sent = await stt_service.send_audio(session.stt_session_id or session.session_id, audio_bytes)
                            if sent:
                                session.audio_chunks_captured += 1
               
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
            # End Deepgram session
            from stt.deepgram_client import get_stt_service
            stt_service = get_stt_service()
            await stt_service.end_session(session.stt_session_id or session_id)
           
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
            await self._close_session_browser(session)
           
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

    async def _close_session_browser(self, session: BotSession) -> None:
        if session.heartbeat_task and session.heartbeat_task is not asyncio.current_task():
            session.heartbeat_task.cancel()
        if session.audio_task and session.audio_task is not asyncio.current_task():
            session.audio_task.cancel()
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
