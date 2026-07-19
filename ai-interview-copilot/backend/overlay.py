"""
Real-time suggestion overlay for AI Interview Copilot — prototype.

Shows exactly two things, live:
  1. The next suggested question (from the question_gen agent)
  2. A checklist of mandatory HR questions and whether each has been asked

The overlay auto-closes if the backend becomes unreachable (instead of
sitting on screen forever after you close the server), and ticks mandatory
questions the instant the backend confirms them via a dedicated
`mandatory_status` WebSocket message — no waiting for the next full state
snapshot.

Usage:
    python overlay.py <interview_session_id>

Requires:
    pip install websockets
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import urllib.request

import websockets

WS_HOST = "localhost"
WS_PORT = 8000
HTTP_BASE = f"http://{WS_HOST}:{WS_PORT}"

# How long the overlay tolerates a dead/unreachable backend before it closes
# itself, and how often it retries the WebSocket connection while down.
BACKEND_DOWN_TIMEOUT_SECONDS = 15
RECONNECT_INTERVAL_SECONDS = 2
QUEUE_POLL_MS = 80  # lower = snappier UI updates, was 150

LOCK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".overlay.lock")

TRANSPARENT_KEY = "#010101"  # Windows-only: this exact color becomes click-through/invisible
TEXT_COLOR = "#39FF14"
DIM_COLOR = "#9CFFA0"
DONE_COLOR = "#5C8A5C"
PENDING_COLOR = "#FFD400"
WARN_COLOR = "#FF6B6B"
RECRUITER_COLOR = "#4FC3F7"
CANDIDATE_COLOR = "#39FF14"
UNKNOWN_COLOR = "#FFD400"
FONT_HEAD = ("Segoe UI", 10, "bold")
FONT_MAIN = ("Segoe UI", 15, "bold")
FONT_SUB = ("Segoe UI", 11)
FONT_SMALL = ("Segoe UI", 9)


def _kill_previous_instance() -> None:
    """If a lock file from a prior run exists, kill that process before starting a new one."""
    if not os.path.exists(LOCK_FILE):
        return
    try:
        with open(LOCK_FILE, "r") as f:
            old_pid = int(f.read().strip())
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/PID", str(old_pid)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.kill(old_pid, 9)
    except Exception:
        pass  # old process already gone, or PID reused — fine either way


def _write_lock() -> None:
    with open(LOCK_FILE, "w") as f:
        f.write(str(os.getpid()))


def _remove_lock() -> None:
    try:
        os.remove(LOCK_FILE)
    except FileNotFoundError:
        pass


class OverlayApp:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.msg_queue: "queue.Queue[dict]" = queue.Queue()
        self.mandatory_questions: list[str] = []
        self.asked_questions: set[str] = set()

        # Speaker role tracking. speaker_roles is diarization_id -> role,
        # refreshed from each state_snapshot but overridden immediately
        # (before the next snapshot arrives) whenever we get a
        # speaker_role_updated confirmation or tag one ourselves, so the
        # UI doesn't flicker back to "unknown" for a moment after tagging.
        self.speaker_roles: dict[str, str] = {}
        self._resolved_diarization_ids: set[str] = set()
        self._last_seq_rendered: int = -1
        self._pending_unknown: tuple[str, str] | None = None  # (diarization_id, sample_text)

        # Backend-down tracking: as soon as we've been unable to reach the
        # backend continuously for BACKEND_DOWN_TIMEOUT_SECONDS, the overlay
        # closes itself instead of sitting on screen forever.
        self._down_since: float | None = None
        self._closing = False

        self.root = tk.Tk()
        self.root.title("Copilot Overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=TRANSPARENT_KEY)
        try:
            self.root.attributes("-transparentcolor", TRANSPARENT_KEY)
        except tk.TclError:
            self.root.attributes("-alpha", 0.88)

        screen_w = self.root.winfo_screenwidth()
        width, height = 460, 520
        self.root.geometry(f"{width}x{height}+{screen_w - width - 30}+50")

        self.status_label = tk.Label(
            self.root, text="Connecting...", fg=DIM_COLOR, bg=TRANSPARENT_KEY, font=FONT_SUB
        )
        self.status_label.pack(anchor="w", padx=12, pady=(10, 6))

        tk.Label(self.root, text="NEXT SUGGESTED QUESTION", fg=DIM_COLOR,
                 bg=TRANSPARENT_KEY, font=FONT_HEAD).pack(anchor="w", padx=12)
        self.question_label = tk.Label(
            self.root, text="—", fg=TEXT_COLOR, bg=TRANSPARENT_KEY, font=FONT_MAIN,
            wraplength=430, justify="left",
        )
        self.question_label.pack(anchor="w", padx=12, pady=(0, 14))

        tk.Label(self.root, text="MANDATORY QUESTIONS", fg=DIM_COLOR,
                 bg=TRANSPARENT_KEY, font=FONT_HEAD).pack(anchor="w", padx=12)

        # A Text widget (not Label) so each mandatory question can be tinted
        # independently — done items go DONE_COLOR, pending stay PENDING_COLOR.
        self.checklist_text = tk.Text(
            self.root, height=8, width=52, bg=TRANSPARENT_KEY, fg=TEXT_COLOR,
            font=FONT_SUB, bd=0, highlightthickness=0, wrap="word", cursor="arrow",
        )
        self.checklist_text.tag_configure("done", foreground=DONE_COLOR)
        self.checklist_text.tag_configure("pending", foreground=PENDING_COLOR)
        self.checklist_text.configure(state="disabled")
        self.checklist_text.pack(anchor="w", padx=12, fill="x")

        # --- Live transcript (speaker-tinted) ---------------------------
        tk.Label(self.root, text="LIVE TRANSCRIPT", fg=DIM_COLOR,
                 bg=TRANSPARENT_KEY, font=FONT_HEAD).pack(anchor="w", padx=12, pady=(10, 0))
        self.transcript_text = tk.Text(
            self.root, height=6, width=52, bg=TRANSPARENT_KEY, fg=TEXT_COLOR,
            font=FONT_SMALL, bd=0, highlightthickness=0, wrap="word", cursor="arrow",
        )
        self.transcript_text.tag_configure("recruiter", foreground=RECRUITER_COLOR)
        self.transcript_text.tag_configure("candidate", foreground=CANDIDATE_COLOR)
        self.transcript_text.tag_configure("unknown", foreground=UNKNOWN_COLOR)
        self.transcript_text.tag_configure("bot", foreground=DIM_COLOR)
        self.transcript_text.configure(state="disabled")
        self.transcript_text.pack(anchor="w", padx=12, fill="x", pady=(2, 6))

        # --- One-tap speaker correction prompt (hidden until needed) ----
        self.tag_prompt_frame = tk.Frame(self.root, bg=TRANSPARENT_KEY)
        self.tag_prompt_label = tk.Label(
            self.tag_prompt_frame, text="", fg=UNKNOWN_COLOR, bg=TRANSPARENT_KEY,
            font=FONT_SMALL, wraplength=430, justify="left",
        )
        self.tag_prompt_label.pack(anchor="w")
        btn_row = tk.Frame(self.tag_prompt_frame, bg=TRANSPARENT_KEY)
        btn_row.pack(anchor="w", pady=(2, 0))
        tk.Button(
            btn_row, text="Tag as Recruiter", font=FONT_SMALL,
            command=lambda: self._tag_pending_speaker("recruiter"),
        ).pack(side="left", padx=(0, 6))
        tk.Button(
            btn_row, text="Tag as Candidate", font=FONT_SMALL,
            command=lambda: self._tag_pending_speaker("candidate"),
        ).pack(side="left")
        # Not packed yet — _render_tag_prompt() packs/unpacks it as needed.

        for widget in (self.root, self.status_label, self.question_label):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)

        self.root.bind("<Escape>", lambda _e: self.root.destroy())
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self.root.after(QUEUE_POLL_MS, self._poll_queue)

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_offset = (event.x, event.y)

    def _on_drag(self, event: tk.Event) -> None:
        x = self.root.winfo_pointerx() - self._drag_offset[0]
        y = self.root.winfo_pointery() - self._drag_offset[1]
        self.root.geometry(f"+{x}+{y}")

    def _poll_queue(self) -> None:
        try:
            while True:
                self._handle_message(self.msg_queue.get_nowait())
        except queue.Empty:
            pass
        if not self._closing:
            self.root.after(QUEUE_POLL_MS, self._poll_queue)

    def _render_checklist(self) -> None:
        self.checklist_text.configure(state="normal")
        self.checklist_text.delete("1.0", "end")
        if not self.mandatory_questions:
            self.checklist_text.insert("end", "—")
        else:
            for i, q in enumerate(self.mandatory_questions):
                asked = q.strip().lower() in self.asked_questions
                mark = "✔ " if asked else "○ "
                tag = "done" if asked else "pending"
                self.checklist_text.insert("end", mark + q, tag)
                if i != len(self.mandatory_questions) - 1:
                    self.checklist_text.insert("end", "\n")
        self.checklist_text.configure(state="disabled")

    def _mark_backend_up(self) -> None:
        self._down_since = None

    @staticmethod
    def _diarization_id_from_speaker_id(speaker_id: str | None) -> str | None:
        """speaker_id on a transcript chunk looks like 'dg:0' — pull '0' back out."""
        if not speaker_id or ":" not in speaker_id:
            return None
        return speaker_id.split(":", 1)[1]

    def _render_transcript(self, transcript: list[dict]) -> None:
        recent = transcript[-8:]
        self.transcript_text.configure(state="normal")
        self.transcript_text.delete("1.0", "end")

        newest_unknown: tuple[str, str] | None = None

        for i, chunk in enumerate(recent):
            role = chunk.get("role") or chunk.get("speaker") or "unknown"
            diar_id = self._diarization_id_from_speaker_id(chunk.get("speaker_id"))
            # A locally-confirmed tag (from us, or from a speaker_role_updated
            # broadcast) takes priority over a possibly-stale snapshot value.
            if diar_id and diar_id in self.speaker_roles:
                role = self.speaker_roles[diar_id]

            tag = role if role in ("recruiter", "candidate", "bot") else "unknown"
            label = {"recruiter": "Recruiter", "candidate": "Candidate", "bot": "Bot"}.get(role, f"Speaker {diar_id}")
            text = chunk.get("text", "")
            self.transcript_text.insert("end", f"[{label}] ", tag)
            self.transcript_text.insert("end", text)
            if i != len(recent) - 1:
                self.transcript_text.insert("end", "\n")

            if tag == "unknown" and diar_id and diar_id not in self._resolved_diarization_ids:
                newest_unknown = (diar_id, text[:80])

        self.transcript_text.configure(state="disabled")
        self.transcript_text.see("end")

        self._pending_unknown = newest_unknown
        self._render_tag_prompt()

    def _render_tag_prompt(self) -> None:
        if self._pending_unknown is None:
            self.tag_prompt_frame.pack_forget()
            return
        diar_id, sample_text = self._pending_unknown
        preview = f'"{sample_text}..."' if sample_text else ""
        self.tag_prompt_label.config(text=f"Speaker {diar_id} isn't identified yet {preview}")
        self.tag_prompt_frame.pack(anchor="w", padx=12, pady=(0, 8), fill="x")

    def _tag_pending_speaker(self, role: str) -> None:
        if self._pending_unknown is None:
            return
        diar_id, _ = self._pending_unknown
        # Update locally right away so the UI reflects it before the
        # backend round-trip / next snapshot arrives.
        self.speaker_roles[diar_id] = role
        self._resolved_diarization_ids.add(diar_id)
        self._pending_unknown = None
        self._render_tag_prompt()
        threading.Thread(target=self._post_speaker_role, args=(diar_id, role), daemon=True).start()

    def _post_speaker_role(self, diarization_id: str, role: str) -> None:
        url = f"{HTTP_BASE}/sessions/{self.session_id}/speaker/{diarization_id}/role?role={role}"
        try:
            req = urllib.request.Request(url, method="POST")
            urllib.request.urlopen(req, timeout=5).read()
        except Exception:
            pass  # best-effort — local UI is already updated; a snapshot will reconcile it

    def _mark_backend_down_and_maybe_close(self) -> None:
        now = time.monotonic()
        if self._down_since is None:
            self._down_since = now
        elapsed = now - self._down_since
        remaining = max(0, BACKEND_DOWN_TIMEOUT_SECONDS - elapsed)
        if elapsed >= BACKEND_DOWN_TIMEOUT_SECONDS:
            self._close_due_to_backend_down()
        else:
            self.status_label.config(
                fg=WARN_COLOR,
                text=f"● Backend unreachable — closing in {int(remaining)}s",
            )

    def _close_due_to_backend_down(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.status_label.config(fg=WARN_COLOR, text="● Backend unreachable — closing")
        self.root.after(800, self.root.destroy)

    def _handle_message(self, msg: dict) -> None:
        msg_type = msg.get("type")

        if msg_type == "connected":
            self._mark_backend_up()
            self.status_label.config(fg=DIM_COLOR, text="● Live")
        elif msg_type == "reconnecting":
            self._mark_backend_down_and_maybe_close()
        elif msg_type == "session_ended":
            self.status_label.config(fg=DIM_COLOR, text="● Session ended — closing")
            self._closing = True
            self.root.after(1500, self.root.destroy)
        elif msg_type == "agent_result" and msg.get("agent") == "question_gen":
            q = (msg.get("payload") or {}).get("next_question")
            if q:
                self.question_label.config(text=q)
        elif msg_type == "mandatory_status":
            # Instant tick — no need to wait for the next state_snapshot.
            q = msg.get("question")
            if q and msg.get("asked", True):
                self.asked_questions.add(q.strip().lower())
                self._render_checklist()
        elif msg_type == "speaker_role_updated":
            diar_id = msg.get("diarization_id")
            role = msg.get("role")
            if diar_id and role:
                self.speaker_roles[str(diar_id)] = role
                self._resolved_diarization_ids.add(str(diar_id))
                if self._pending_unknown and self._pending_unknown[0] == str(diar_id):
                    self._pending_unknown = None
                    self._render_tag_prompt()
        elif msg_type == "state_snapshot":
            state = msg.get("state") or {}
            context = state.get("context") or {}
            self.mandatory_questions = context.get("mandatory_hr_questions") or self.mandatory_questions
            snapshot_asked = state.get("asked_questions") or []
            self.asked_questions |= {a.strip().lower() for a in snapshot_asked}
            self._render_checklist()
            self._render_transcript(state.get("transcript") or [])

    def run(self) -> None:
        threading.Thread(target=self._ws_thread, daemon=True).start()
        try:
            self.root.mainloop()
        finally:
            _remove_lock()

    def _ws_thread(self) -> None:
        asyncio.run(self._ws_listen())

    async def _ws_listen(self) -> None:
        uri = f"ws://{WS_HOST}:{WS_PORT}/ws/{self.session_id}"
        while not self._closing:
            try:
                async with websockets.connect(uri, open_timeout=5) as ws:
                    self.msg_queue.put({"type": "connected"})
                    async for raw in ws:
                        if self._closing:
                            break
                        try:
                            self.msg_queue.put(json.loads(raw))
                        except json.JSONDecodeError:
                            pass
            except Exception:
                self.msg_queue.put({"type": "reconnecting"})
                await asyncio.sleep(RECONNECT_INTERVAL_SECONDS)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python overlay.py <interview_session_id>")
        sys.exit(1)

    _kill_previous_instance()
    _write_lock()
    OverlayApp(sys.argv[1]).run()