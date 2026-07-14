"""
Simulates a live interview by POSTing transcript chunks to the API at a
realistic pace. Stands in for Zoom audio + streaming STT (§14, §15 of
the architecture doc) until Phase 2 wires up a real provider.

Usage:
    python scripts/simulate_interview.py
"""

import time

import requests

BASE_URL = "http://localhost:8000"

CONTEXT = {
    "job_description": (
        "Senior Backend Engineer. Must have 5+ years with distributed systems, "
        "Kafka or similar event streaming, and Python or Go. Leadership experience a plus."
    ),
    "resume_text": (
        "Jane Doe - 6 years backend engineering. Built payment services at FinCo. "
        "Mentions 'familiarity with messaging queues' but no explicit Kafka experience listed."
    ),
    "mandatory_hr_questions": [
        "Are you legally authorized to work in this country?",
        "What are your salary expectations?",
    ],
    "company_guidelines": "Be respectful of candidate time; interview should run 45 minutes.",
}

SCRIPT = [
    ("recruiter", "Thanks for joining. Can you walk me through your experience with distributed systems?"),
    ("candidate", "Sure — at FinCo I led the migration of our payment pipeline to Kafka, handling about 2 million events a day."),
    ("recruiter", "Interesting, tell me more about the challenges there."),
    ("candidate", "The main challenge was ensuring exactly-once processing for the payment events, so we built idempotency keys."),
    ("candidate", "Honestly I wasn't the lead on that project, I was more of a supporting engineer, but I was heavily involved."),
]


def main() -> None:
    resp = requests.post(f"{BASE_URL}/sessions", json=CONTEXT)
    resp.raise_for_status()
    session = resp.json()
    session_id = session["session_id"]
    print(f"Created session {session_id}")
    print(f"Open frontend/index.html and connect to session {session_id} to watch live.\n")

    for i, (speaker, text) in enumerate(SCRIPT):
        chunk = {
            "session_id": session_id,
            "speaker": speaker,
            "text": text,
            "sequence_no": i,
        }
        print(f"[{speaker}] {text}")
        r = requests.post(f"{BASE_URL}/sessions/{session_id}/transcript", json=chunk)
        r.raise_for_status()
        time.sleep(2)

    print("\nDone. Final state:")
    final = requests.get(f"{BASE_URL}/sessions/{session_id}").json()
    print(f"  Suggested next question: {final.get('suggested_next_question')}")
    print(f"  Follow-up probes: {final.get('followup_probes')}")
    print(f"  Notes: {final.get('notes')}")


if __name__ == "__main__":
    main()
