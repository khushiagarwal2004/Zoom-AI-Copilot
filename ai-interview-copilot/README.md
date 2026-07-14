# AI Interview Copilot

A real-time AI assistant for interviewers that provides live suggestions, 
follow-up probes, and notes during interviews.

## Architecture Overview

This project follows a **3-phase architecture** for incremental development:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              PHASE PROGRESSION                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Phase 1 (Core Loop)          Phase 2 (Production)        Phase 3 (Scale)  │
│  ─────────────────────        ─────────────────────       ────────────────  │
│  • Single process             • Redis + Postgres          • Kafka/Redpanda  │
│  • In-memory state            • Real STT (Deepgram)       • Kubernetes      │
│  • 3 agents                   • All 10 agents             • Multi-tenant    │
│  • Mock input                 • LangGraph                 • Full observability
│  • Simple HTML dashboard      • Zoom integration          • CI/CD           │
│                               • Hybrid routing                              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Phase 1 — Core Loop (Local Development)

**Goal**: Prove the "transcript chunk → AI agent → live suggestion" loop works at all.

### Features
- ✅ Single FastAPI process, no event bus (in-memory queue)
- ✅ In-memory `InterviewState` dict instead of Redis
- ✅ No Postgres — optional local JSON for persistence
- ✅ 3 agents only, run sequentially: Question Generator, Follow-up Agent, Notes Agent
- ✅ Manual/mock transcript input via REST endpoint
- ✅ Plain WebSocket + static HTML page
- ✅ One LLM call pattern (supports Anthropic, Groq, Ollama, or Mock)

### Quick Start (Phase 1)

```bash
# 1. Navigate to Phase 1 directory
cd ai-interview-copilot/backend

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set environment variable (or use mock mode)
export LLM_PROVIDER=mock  # Or set ANTHROPIC_API_KEY, GROQ_API_KEY, etc.

# 5. Run Phase 1 server
uvicorn main_phase1:app --reload --port 8000

# 6. Run simulation
python scripts/simulate_interview.py

# 7. Open frontend/index.html to see live updates
```

### Phase 1 Project Structure

```
backend/
├── main_phase1.py          # Phase 1 entrypoint (no Redis/Postgres)
├── orchestrator.py          # Sequential agent orchestration
├── models.py                # Pydantic data models
├── config.py                # Configuration
├── state.py                 # In-memory state store
├── llm_client.py            # Direct LLM client
└── agents/
    ├── question_gen.py      # Suggests next question
    ├── followup.py          # Flags probe-worthy answers
    └── notes.py             # Captures notable moments
```

---

## Phase 2 — Production Ready

**Goal**: Real inputs, all agents, proper storage, and integrations.

### Features
- ✅ Real STT integration (Deepgram streaming) with diarization
- ✅ Redis for hot session state, Postgres for durable storage
- ✅ pgvector for resume/JD RAG similarity search
- ✅ All 10 agents (see agents table below)
- ✅ LangGraph for stateful graph orchestration
- ✅ Zoom RTMS/Apps SDK integration
- ✅ Prompt caching + hybrid model routing (Haiku/Sonnet or Groq/Ollama)
- ✅ Docker Compose for local development

### Quick Start (Phase 2)

```bash
# 1. Start infrastructure
docker-compose up -d redis postgres

# 2. Configure environment
cp backend/.env.example backend/.env
# Edit .env with your API keys

# 3. Run Phase 2 server
cd backend
uvicorn main:app --reload --port 8000

# Or run everything with Docker:
docker-compose up -d
```

### All 10 Agents

| Agent | Tier | Purpose |
|-------|------|---------|
| Question Gen | Fast | Suggests next best question |
| Follow-up | Fast | Flags probe-worthy answers |
| Notes | Fast | Captures notable moments |
| Reminder | Fast | Reminds about mandatory items |
| Resume Verification | Reasoning | Cross-references claims vs resume |
| Skill Scoring | Reasoning | Assesses demonstrated skills |
| Knowledge Explainer | Reasoning | Explains technical terms |
| Timeline | Reasoning | Tracks key interview events |
| Monitoring | Reasoning | Monitors interview health |
| Recommendation | Reasoning | Generates hiring recommendation |

### Phase 2 Project Structure

```
backend/
├── main.py                  # Phase 2 entrypoint (Redis + Postgres)
├── config.py                # Pydantic-settings configuration
├── models.py                # Pydantic data models
├── state.py                 # Redis session store
├── orchestrator.py          # Legacy sequential orchestrator (fallback)
├── requirements.txt
├── Dockerfile
├── db/
│   ├── init.sql             # Database schema with pgvector
│   └── repository.py        # Async database operations
├── agents/                  # All 10 agents
│   ├── question_gen.py
│   ├── followup.py
│   ├── notes.py
│   ├── reminder.py
│   ├── resume_verification.py
│   ├── skill_scoring.py
│   ├── knowledge_explainer.py
│   ├── timeline.py
│   ├── monitoring.py
│   └── recommendation.py
├── graph/
│   └── orchestrator.py      # LangGraph state machine
├── llm/
│   └── router.py            # Hybrid model routing + caching
└── stt/
    └── deepgram_client.py   # Real-time STT
```

---

## Phase 3 — Production Hardening & Scale

**Goal**: Enterprise-ready, scalable, observable.

### Features (Roadmap)
- ⏳ Kafka/Redpanda event bus replacing in-memory queue
- ⏳ Dockerize everything, deploy to Kubernetes with HPA
- ⏳ OpenTelemetry tracing + Prometheus/Grafana/Loki
- ⏳ CI/CD (GitHub Actions + ArgoCD, canary rollouts)
- ⏳ Security/compliance layer (RBAC, encryption, audit logging)
- ⏳ Multi-tenant quotas, read replicas, vector DB scale-out

### Phase 3 Project Structure (Planned)

```
ai-interview-copilot/
├── charts/                  # Helm charts for Kubernetes
├── terraform/               # Infrastructure as code
├── .github/
│   └── workflows/           # CI/CD pipelines
├── services/
│   ├── api/                 # API service
│   ├── agent-worker/        # Agent processing workers
│   ├── stt-service/         # Dedicated STT service
│   └── zoom-webhook/        # Zoom webhook handler
├── observability/
│   ├── prometheus/          # Metrics
│   ├── grafana/             # Dashboards
│   └── loki/                # Logs
└── security/
    ├── policies/            # RBAC policies
    └── audit/               # Audit logging
```

---

## API Endpoints

### Sessions
```
POST /sessions                    # Create new interview
GET  /sessions/{session_id}       # Get session state
GET  /sessions                    # List all sessions
DELETE /sessions/{session_id}     # End session
```

### Transcripts
```
POST /sessions/{session_id}/transcript  # Process transcript chunk
```

### Real-Time STT (Phase 2)
```
POST /sessions/{session_id}/stt/start   # Start STT session
POST /sessions/{session_id}/stt/audio   # Stream audio
POST /sessions/{session_id}/stt/end     # End STT session
```

### WebSocket
```
WS /ws/{session_id}                     # Real-time updates
```

### Zoom Integration (Phase 2)
```
POST /zoom/webhook                      # Zoom webhook events
POST /zoom/rtms                         # Real-Time Media Streaming
```

### Monitoring
```
GET /health                             # Health check with feature status
GET /stats                              # Cache stats and metrics
```

---

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | Provider: anthropic, groq, ollama, mock | auto-detected |
| `ANTHROPIC_API_KEY` | Anthropic API key | required for anthropic |
| `GROQ_API_KEY` | Groq API key | required for groq |
| `DEEPGRAM_API_KEY` | Deepgram STT key | optional |
| `REDIS_URL` | Redis connection URL | redis://localhost:6379 |
| `DATABASE_URL` | Postgres connection URL | localhost:5432 |
| `LANGGRAPH_CHECKPOINTER` | redis, postgres, or memory | memory |
| `ZOOM_ACCOUNT_ID` | Zoom Server-to-Server OAuth Account ID | optional |
| `ZOOM_CLIENT_ID` | Zoom app client ID | optional |
| `ZOOM_CLIENT_SECRET` | Zoom app client secret | optional |
| `ZOOM_WEBHOOK_SECRET` | Zoom webhook secret token | optional |
| `ZOOM_VERIFICATION_TOKEN` | Zoom verification token | optional |

### LLM Provider Options

**Anthropic (Recommended)**
```bash
export ANTHROPIC_API_KEY=sk-ant-...
# Hybrid routing: Haiku for fast, Sonnet for reasoning
```

**Groq (Fast Inference)**
```bash
export GROQ_API_KEY=gsk-...
export LLM_PROVIDER=groq
```

**Ollama (Local & Free)**
```bash
ollama pull llama3.1
ollama serve
export LLM_PROVIDER=ollama
```

**Mock Mode (Testing)**
```bash
export LLM_PROVIDER=mock
# No API key needed
```

---

## Zoom Real-Time Integration

This section explains how to set up real-time Zoom integration for live interview assistance.

### How It Works

```
┌─────────────┐     Webhook Events      ┌──────────────────┐
│   Zoom      │ ──────────────────────▶ │  FastAPI Backend │
│   Meeting   │                         │  /zoom/webhook   │
│             │     RTMS Audio Stream   │                  │
│             │ ──────────────────────▶ │  /zoom/rtms      │
└─────────────┘                         └────────┬─────────┘
                                                 │
                                                 ▼
                                        ┌──────────────────┐
                                        │   Deepgram STT   │
                                        │   (Real-time)    │
                                        └────────┬─────────┘
                                                 │
                                                 ▼
                                        ┌──────────────────┐
                                        │   AI Agents      │
                                        │   (Processing)   │
                                        └──────────────────┘
```

### Step-by-Step Setup

#### Step 1: Create a Zoom Server-to-Server OAuth App

1. Go to [Zoom App Marketplace](https://marketplace.zoom.us/)
2. Click **Develop** → **Build App**
3. Choose **Server-to-Server OAuth**
4. Fill in app details and copy credentials:
   - **Account ID** → `ZOOM_ACCOUNT_ID`
   - **Client ID** → `ZOOM_CLIENT_ID`
   - **Client Secret** → `ZOOM_CLIENT_SECRET`

5. Add the following **Scopes**:
   ```
   meeting:read
   meeting:write
   recording:read
   user:read
   ```

#### Step 2: Enable Webhooks

1. In your Zoom App, go to **Feature** → **Event Subscriptions**
2. Click **Add Event Subscription**
3. Generate a **Secret Token** → save as `ZOOM_WEBHOOK_SECRET`
4. Subscribe to these events:
   - `meeting.started`
   - `meeting.ended`
   - `meeting.participant_joined`
   - `meeting.participant_left`
   - `recording.completed`

#### Step 3: Expose Your Server (Development)

For local development, use ngrok to create a public URL:

```bash
# Install ngrok from https://ngrok.com
# Then expose your local server:
ngrok http 8000

# You'll see output like:
# Forwarding: https://abc123.ngrok-free.app -> http://localhost:8000
```

#### Step 4: Set Webhook URL in Zoom

Use your public URL in Zoom App settings:

```
Webhook URL: https://your-domain.com/zoom/webhook
```

When you save this URL, Zoom sends a validation request. Your server automatically responds with the correct encrypted token.

#### Step 5: Configure Environment Variables

Add these to your `.env` file:

```env
# Zoom Integration
ZOOM_ACCOUNT_ID=your_account_id_here
ZOOM_CLIENT_ID=your_client_id_here
ZOOM_CLIENT_SECRET=your_client_secret_here
ZOOM_WEBHOOK_SECRET=your_webhook_secret_here

# Deepgram (for real-time STT)
DEEPGRAM_API_KEY=your_deepgram_api_key_here
```

#### Step 6: Start the Server

```bash
cd ai-interview-copilot/backend
uvicorn main:app --port 8000
```

#### Step 7: Test the Integration

1. Check the `/health` endpoint:
   ```bash
   curl http://localhost:8000/health
   # Should show: "zoom_integration": true
   ```

2. Add webhook URL in Zoom App - it should validate successfully

3. Start a Zoom meeting and watch the server logs for webhook events

### Zoom API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/zoom/webhook` | POST | Receives Zoom webhook events |
| `/zoom/rtms` | POST | Handles RTMS audio streaming |
| `/zoom/meeting/{meeting_id}` | GET | Get meeting details |
| `/zoom/meeting/{meeting_id}/participants` | GET | Get live participants |
| `/zoom/meeting/{meeting_id}/start-rtms` | POST | Manually start RTMS |

### Troubleshooting

**Webhook validation fails:**
- Ensure `ZOOM_WEBHOOK_SECRET` matches the secret token in Zoom App settings
- Check server logs for the validation request details

**No webhook events received:**
- Verify the webhook URL is publicly accessible (use ngrok for local development)
- Check Zoom App settings for event subscription status

**RTMS not working:**
- RTMS is a premium feature - contact Zoom Sales to enable it
- Ensure your Zoom account is authorized for the app

### Production Deployment

For production, ensure:
1. Use a proper domain with SSL certificate
2. Deploy behind a reverse proxy (nginx, Traefik)
3. Use environment variables or secrets manager for credentials
4. Set up webhook signature verification (already implemented)

---

## Architecture Diagram

```
                    ┌─────────────────────────────────────────┐
                    │           FastAPI Backend               │
                    │                                         │
┌─────────┐         │  ┌─────────────────────────────────┐   │
│  Zoom   │────────▶│  │  WebSocket / REST Endpoints     │   │
│ RTMS    │         │  └──────────────┬──────────────────┘   │
└─────────┘         │                 │                      │
                    │                 ▼                      │
┌─────────┐         │  ┌─────────────────────────────────┐   │
│Deepgram │────────▶│  │     LangGraph Orchestrator      │   │
│  STT    │         │  │  ┌───────┐  ┌───────┐          │   │
└─────────┘         │  │  │ Fast  │  │Reason │          │   │
                    │  │  │Agents │  │Agents │          │   │
┌─────────┐         │  │  └───┬───┘  └───┬───┘          │   │
│  Redis  │◀───────│  └──────┼──────────┼───────────────┘   │
│  Pub/Sub│         │         │          │                   │
└─────────┘         │         ▼          ▼                   │
                    │  ┌─────────────────────────────────┐   │
┌─────────┐         │  │        LLM Router               │   │
│Postgres │◀───────│  │  ┌─────┐  ┌────────┐  ┌──────┐  │   │
│+pgvector│         │  │  │Cache│  │Anthropic│  │Groq │  │   │
└─────────┘         │  │  └─────┘  └────────┘  └──────┘  │   │
                    │  └─────────────────────────────────┘   │
                    └─────────────────────────────────────────┘
```

---

## Development

### Adding a New Agent

1. Create `backend/agents/your_agent.py`:
```python
from models import AgentOutput, InterviewState
from llm.router import AgentType, get_router

SYSTEM_PROMPT = "..."

def should_run(state: InterviewState) -> bool:
    return True  # your logic

def run(state: InterviewState) -> AgentOutput | None:
    if not should_run(state):
        return None
    # Your agent logic
    return AgentOutput(...)
```

2. Add to `AgentType` enum in `llm/router.py`
3. Add to `AGENT_TIER_MAP` with appropriate tier
4. Add node to `graph/orchestrator.py`

### Running Tests

```bash
# Unit tests
pytest tests/

# With coverage
pytest --cov=backend tests/
```

---

## Monitoring & Observability

- **Health Endpoint**: `/health` reports all feature statuses
- **Cache Stats**: `/stats` shows prompt cache hit rates
- **Structured Logging**: JSON logs in production
- **OpenTelemetry**: Ready for tracing integration (Phase 3)

---

## Security Considerations

For production deployment:

1. **Authentication**: OAuth2/OIDC (Phase 3)
2. **Authorization**: Role-based access control (Phase 3)
3. **Encryption**: TLS for all connections
4. **Secrets**: Use AWS Secrets Manager / HashiCorp Vault
5. **Rate Limiting**: Per-user limits
6. **Input Validation**: Sanitize all inputs

---

## License

MIT License - See LICENSE file for details.