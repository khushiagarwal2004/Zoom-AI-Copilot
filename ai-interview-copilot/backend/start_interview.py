"""
One-command interview start for AI Interview Copilot.

Calls /bot/join with your interview context, then automatically launches
the overlay HUD pointed at the returned interview_session_id — no manual
copy-pasting of IDs or opening a browser console required.

Usage:
    python start_interview.py <meeting_id> <meeting_password>

Edit JOB_DESCRIPTION / RESUME_TEXT / MANDATORY_QUESTIONS below per interview,
or extend this script to take them as CLI args / read from a file.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

BACKEND_URL = "http://localhost:8000"

JOB_DESCRIPTION = "Senior Python Engineer. Must know FastAPI, PostgreSQL, Redis."
RESUME_TEXT = "5 years Python, FastAPI, PostgreSQL experience."
MANDATORY_QUESTIONS = ["Tell me about yourself", "Why this role?"]

DISPLAY_NAME = "AI Interview Copilot"


def bot_join(meeting_id: str, meeting_password: str) -> dict:
    query = urllib.parse.urlencode({
        "meeting_id": meeting_id,
        "meeting_password": meeting_password,
        "display_name": DISPLAY_NAME,
    })
    url = f"{BACKEND_URL}/bot/join?{query}"

    body = json.dumps({
        "job_description": JOB_DESCRIPTION,
        "resume_text": RESUME_TEXT,
        "mandatory_hr_questions": MANDATORY_QUESTIONS,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=body, method="POST",
                                  headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(f"/bot/join failed ({e.code}): {e.read().decode('utf-8')}")
        sys.exit(1)


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python start_interview.py <meeting_id> <meeting_password>")
        sys.exit(1)

    meeting_id, meeting_password = sys.argv[1], sys.argv[2]

    print(f"Joining meeting {meeting_id}...")
    result = bot_join(meeting_id, meeting_password)

    print(json.dumps(result, indent=2))

    interview_session_id = result.get("interview_session_id")
    if not interview_session_id:
        print("No interview_session_id in response — not launching overlay.")
        sys.exit(1)

    print(f"Launching overlay for session {interview_session_id}...")
    subprocess.Popen([sys.executable, "overlay.py", interview_session_id])


if __name__ == "__main__":
    main()
