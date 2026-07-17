"""
All agents for AI Interview Copilot Phase 2.

Fast Tier Agents (Haiku):
- question_gen: Suggests next best question
- followup: Flags probe-worthy answers  
- notes: Captures notable moments
- reminder: Reminds about mandatory items

Reasoning Tier Agents (Sonnet):
- resume_verification: Cross-references claims vs resume
- skill_scoring: Assesses demonstrated skills
- knowledge_explainer: Explains technical terms
- timeline: Tracks key interview events
- monitoring: Monitors interview health
- recommendation: Generates hiring recommendation
"""

# Fast tier agents
from agents.question_gen import run as question_gen_run
from agents.followup import run as followup_run
from agents.notes import run as notes_run
from agents.reminder import run as reminder_run

# Reasoning tier agents
from agents.resume_verification import run as resume_verification_run
from agents.skill_scoring import run as skill_scoring_run
from agents.knowledge_explainer import run as knowledge_explainer_run
from agents.timeline import run as timeline_run
from agents.monitoring import run as monitoring_run
from agents.recommendation import run as recommendation_run

# Module imports for backward compatibility
import agents.question_gen
import agents.followup
import agents.notes
import agents.reminder
import agents.skill_scoring
import agents.resume_verification
import agents.knowledge_explainer
import agents.timeline
import agents.monitoring
import agents.recommendation

__all__ = [
    # Fast tier
    "question_gen_run",
    "followup_run", 
    "notes_run",
    "reminder_run",
    # Reasoning tier
    "resume_verification_run",
    "skill_scoring_run",
    "knowledge_explainer_run",
    "timeline_run",
    "monitoring_run",
    "recommendation_run",
    # Module refs
    "question_gen",
    "followup",
    "notes",
    "reminder",
    "skill_scoring",
    "resume_verification",
    "knowledge_explainer",
    "timeline",
    "monitoring",
    "recommendation",
]
