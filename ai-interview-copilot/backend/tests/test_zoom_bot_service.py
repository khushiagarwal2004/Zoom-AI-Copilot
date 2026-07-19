import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zoom.bot_service import BotConfig, BotSession, ZoomBotService
from stt.deepgram_client import DeepgramSTTService, STTSession, SpeakerType
from speaker_manager import SpeakerManager
from models import SpeakerRole, TranscriptChunk


def make_config(**overrides):
    values = {
        "zoom_client_id": "",
        "zoom_client_secret": "",
        "zoom_account_id": "",
        "bot_email": "bot@example.com",
        "bot_password": "secret",
        "join_timeout_seconds": 1,
        "max_join_retries": 1,
    }
    values.update(overrides)
    return BotConfig(**values)


class FakeElement:
    def __init__(
        self,
        value="",
        *,
        text="",
        tag_name="button",
        role=None,
        parent=None,
        remove_on_click=False,
        owner=None,
    ):
        self.value = value
        self.text = text
        self.tag_name = tag_name
        self.role = role
        self.parent = parent
        self.remove_on_click = remove_on_click
        self.owner = owner
        self.clicked = False

    async def click(self):
        self.clicked = True
        if self.remove_on_click and self.owner:
            self.owner.elements.remove(self)

    async def fill(self, value):
        self.value = value

    async def input_value(self):
        return self.value


class FakeHandle:
    def __init__(self, element):
        self.element = element

    async def evaluate(self, script):
        clickable = self.element.parent or self.element
        await clickable.click()
        return {
            "tagName": clickable.tag_name.upper(),
            "role": clickable.role or "",
            "className": "",
            "text": clickable.text or self.element.text,
        }


class FakeLocator:
    def __init__(self, element=None):
        self.element = element

    @property
    def first(self):
        return self

    async def click(self, **kwargs):
        if not self.element:
            raise TimeoutError("locator not found")
        await self.element.click()

    async def element_handle(self, **kwargs):
        if not self.element:
            raise TimeoutError("locator not found")
        return FakeHandle(self.element)

    async def count(self):
        return 1 if self.element else 0


class FakePage:
    def __init__(self, elements=None, frames=None):
        self.url = "about:blank"
        self.selectors = {}
        self.elements = elements or []
        for element in self.elements:
            element.owner = self
        self.frames = frames or []
        self.main_frame = self
        self.goto_calls = []
        self.filled = []

    async def goto(self, url, **kwargs):
        self.goto_calls.append(url)
        self.url = url

    async def wait_for_selector(self, selector, **kwargs):
        if selector not in self.selectors:
            raise TimeoutError(selector)
        return self.selectors[selector]

    async def query_selector(self, selector):
        return self.selectors.get(selector)

    async def fill(self, selector, value):
        self.filled.append((selector, value))
        self.selectors.setdefault(selector, FakeElement()).value = value

    async def wait_for_load_state(self, *args, **kwargs):
        return None

    def get_by_role(self, role, name):
        for element in self.elements:
            is_button = element.tag_name == "button" or element.role == role
            if is_button and name.search(element.text):
                return FakeLocator(element)
        return FakeLocator()

    def get_by_text(self, name):
        for element in self.elements:
            if name.search(element.text):
                return FakeLocator(element)
        return FakeLocator()

    async def evaluate(self, script):
        for element in self.elements:
            text = element.text
            if "Continue without microphone and camera" in text or "Join without audio" in text:
                clickable = element.parent or element
                await clickable.click()
                return {
                    "tagName": clickable.tag_name.upper(),
                    "role": clickable.role or "",
                    "className": "",
                    "text": clickable.text or element.text,
                }
        return None


class ZoomBotServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_ensure_logged_in_skips_zoom_signin_by_default(self):
        service = ZoomBotService(make_config(login_required=False))
        page = FakePage()

        await service._ensure_logged_in(page)

        self.assertEqual(page.goto_calls, [])

    async def test_fill_first_available_uses_first_matching_selector(self):
        service = ZoomBotService(make_config())
        page = FakePage()
        page.selectors["input[name='display_name']"] = FakeElement()

        filled = await service._fill_first_available(
            page,
            ["missing", "input[name='display_name']"],
            "Eazy Recruit Bot",
            timeout=1,
        )

        self.assertTrue(filled)
        self.assertEqual(page.selectors["input[name='display_name']"].value, "Eazy Recruit Bot")

    async def test_media_permission_dialog_clicks_normal_button(self):
        service = ZoomBotService(make_config())
        button = FakeElement(text="Continue without microphone and camera", tag_name="button")
        page = FakePage(elements=[button])

        handled = await service._handle_media_permission_dialog(page)

        self.assertTrue(handled)
        self.assertTrue(button.clicked)

    async def test_media_permission_dialog_clicks_role_button(self):
        service = ZoomBotService(make_config())
        button = FakeElement(
            text="Continue without microphone and camera",
            tag_name="span",
            role="button",
        )
        page = FakePage(elements=[button])

        handled = await service._handle_media_permission_dialog(page)

        self.assertTrue(handled)
        self.assertTrue(button.clicked)

    async def test_media_permission_dialog_clicks_nested_clickable_parent(self):
        service = ZoomBotService(make_config())
        parent = FakeElement(text="", tag_name="div", role=None)
        child = FakeElement(
            text="Continue without microphone and camera",
            tag_name="span",
            parent=parent,
        )
        page = FakePage(elements=[child])

        handled = await service._handle_media_permission_dialog(page)

        self.assertTrue(handled)
        self.assertTrue(parent.clicked)
        self.assertFalse(child.clicked)

    async def test_media_permission_dialog_searches_iframe(self):
        service = ZoomBotService(make_config())
        button = FakeElement(text="Continue without microphone and camera", tag_name="button")
        frame = FakePage(elements=[button])
        frame.url = "https://app.zoom.us/wc/frame"
        page = FakePage(frames=[frame])

        handled = await service._handle_media_permission_dialog(page)

        self.assertTrue(handled)
        self.assertTrue(button.clicked)

    async def test_media_permission_dialog_disappears_after_click(self):
        service = ZoomBotService(make_config())
        button = FakeElement(
            text="Continue without microphone and camera",
            tag_name="button",
            remove_on_click=True,
        )
        page = FakePage(elements=[button])

        handled = await service._handle_media_permission_dialog(page)

        self.assertTrue(handled)
        self.assertEqual(page.elements, [])

    async def test_click_first_available_supports_zoom_join_from_browser_text(self):
        service = ZoomBotService(make_config())
        page = FakePage()
        selector = 'button:has-text("Join from browser")'
        page.selectors[selector] = FakeElement()

        clicked = await service._click_first_available(
            page,
            ['button:has-text("Join from Your Browser")', selector],
            timeout=1,
        )

        self.assertTrue(clicked)
        self.assertTrue(page.selectors[selector].clicked)

    async def test_verify_joined_does_not_join_computer_audio(self):
        service = ZoomBotService(make_config())
        page = FakePage()
        joined_selector = '[data-testid="meeting-container"], .meeting-client, .footer-button-base, button[aria-label*="Leave"], button:has-text("Leave"), [aria-label*="meeting controls" i]'
        audio_selector = 'button:has-text("Join with Computer Audio")'
        page.selectors[joined_selector] = FakeElement()
        page.selectors[audio_selector] = FakeElement()

        await service._verify_joined(page, "Eazy Recruit Bot")

        self.assertFalse(page.selectors[audio_selector].clicked)

    def test_build_join_urls_tries_invite_and_web_client_routes(self):
        urls = ZoomBotService._build_join_urls(
            "936 869 25026",
            "999153",
            "https://zoom.us/j/93686925026?pwd=999153",
        )

        self.assertEqual(urls[0], "https://zoom.us/j/93686925026?pwd=999153")
        self.assertIn("https://app.zoom.us/wc/93686925026/join?pwd=999153", urls)
        self.assertIn("https://zoom.us/wc/93686925026/join?pwd=999153", urls)

    async def test_capture_audio_starts_stt_with_interview_session(self):
        calls = []

        class FakeSttService:
            async def start_session(self, session_id, on_transcript):
                calls.append((session_id, on_transcript))

        service = ZoomBotService(make_config())

        async def fake_inject_audio_capture(session):
            return None

        service._inject_audio_capture = fake_inject_audio_capture
        session = BotSession(
            session_id="bot-session",
            meeting_id="123456789",
            interview_session_id="interview-session",
        )

        with patch("stt.deepgram_client.get_stt_service", return_value=FakeSttService()):
            await service._capture_audio(session)

        self.assertEqual(calls[0][0], "interview-session")
        self.assertEqual(session.stt_session_id, "interview-session")


class SpeakerMappingTests(unittest.TestCase):
    def test_unknown_first_speaker_defaults_to_recruiter_then_candidate(self):
        service = DeepgramSTTService()
        session = STTSession(session_id="interview-session")

        first = service._identify_speaker(session, 0, "Good morning and welcome")
        second = service._identify_speaker(session, 1, "Thanks for having me")

        self.assertEqual(first, SpeakerType.RECRUITER)
        self.assertEqual(second, SpeakerType.CANDIDATE)

    def test_speaker_manager_upgrades_unknown_role_from_later_hint(self):
        manager = SpeakerManager(session_id="interview-session")
        chunk = TranscriptChunk(
            session_id="interview-session",
            speaker="unknown",
            text="Hello",
            sequence_no=0,
            speaker_id="0",
            role=SpeakerRole.UNKNOWN,
        )
        manager.normalize_chunk(chunk, source_speaker_id="0", role_hint=SpeakerRole.UNKNOWN)

        updated_chunk = TranscriptChunk(
            session_id="interview-session",
            speaker="candidate",
            text="I have five years of experience",
            sequence_no=1,
            speaker_id="0",
            role=SpeakerRole.CANDIDATE,
        )
        manager.normalize_chunk(updated_chunk, source_speaker_id="0", role_hint=SpeakerRole.CANDIDATE)

        self.assertEqual(updated_chunk.role, SpeakerRole.CANDIDATE)
        self.assertEqual(updated_chunk.speaker, "candidate")


if __name__ == "__main__":
    unittest.main()
