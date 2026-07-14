# Zoom SDK + Deepgram Real-Time Integration Guide

This guide explains how to set up real-time AI-powered interview assistance using Zoom Apps SDK and Deepgram STT.

## Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         REAL-TIME DATA FLOW                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Zoom Meeting                                                               │
│       │                                                                     │
│       ▼                                                                     │
│  Zoom App (sdk-integration.html)                                           │
│       │                                                                     │
│       ├──► Microphone Capture (Web Audio API)                              │
│       │         │                                                           │
│       │         ▼                                                           │
│       │    Deepgram WebSocket (wss://api.deepgram.com/v1/listen)           │
│       │         │                                                           │
│       │         ▼                                                           │
│       │    Real-time Transcript                                            │
│       │         │                                                           │
│       │         ▼                                                           │
│       └──► Backend WebSocket (/ws/{session_id})                            │
│                 │                                                           │
│                 ▼                                                           │
│            AI Agents (10 agents processing)                                 │
│                 │                                                           │
│                 ▼                                                           │
│            Real-time Suggestions → Dashboard                                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Step 1: Get Required API Keys

### 1.1 Get Deepgram API Key

1. Go to [Deepgram Console](https://console.deepgram.com/)
2. Sign up for a free account
3. Create a new project
4. Copy your **API Key**

**Free Tier Limits:**
- $200 in free credits
- Pay-as-you-go after that

### 1.2 Set Up Zoom App (For In-Meeting Use)

1. Go to [Zoom App Marketplace](https://marketplace.zoom.us/)
2. Click **Develop** → **Create Zoom App**
3. Choose **Zoom Apps** (NOT Server-to-Server OAuth)
4. Fill in app details:
   - App Name: "AI Interview Copilot"
   - Short Description: "Real-time AI interview assistant"
   - Long Description: Detailed description

5. Configure **App Capabilities**:
   - ✅ browserAudio
   - ✅ meetingContext
   - ✅ getUserContext
   - ✅ getMeetingParticipants
   - ✅ sendAppInvitationToAllParticipants

6. Add **Redirect URL for Allow Listing**:
   ```
   http://localhost:8000
   https://your-domain.com
   ```

7. Copy credentials:
   - **Client ID**
   - **Client Secret**

## Step 2: Configure Environment

### 2.1 Update .env File

```env
# LLM Provider (Groq or Anthropic)
GROQ_API_KEY=your_groq_api_key

# Deepgram for STT
DEEPGRAM_API_KEY=your_deepgram_api_key

# Redis and Postgres
REDIS_URL=redis://localhost:6379
DATABASE_URL=postgresql://copilot:copilot_secret@localhost:5432/interview_copilot

# Zoom Integration (optional - for webhooks)
ZOOM_ACCOUNT_ID=your_zoom_account_id
ZOOM_CLIENT_ID=your_zoom_client_id
ZOOM_CLIENT_SECRET=your_zoom_client_secret
ZOOM_WEBHOOK_SECRET=your_webhook_secret
```

### 2.2 Start Infrastructure

```bash
# Start Redis and Postgres
cd ai-interview-copilot
docker-compose up -d redis postgres

# Or start everything
docker-compose up -d
```

## Step 3: Start the Backend

```bash
cd ai-interview-copilot/backend

# Install dependencies
pip install -r requirements.txt

# Start server
uvicorn main:app --reload --port 8000
```

Expected output:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

## Step 4: Open the Dashboard

### Option A: Browser Mode (No Zoom Required)

1. Open in Chrome or Edge:
   ```
   ai-interview-copilot/frontend/zoom-app/sdk-integration.html
   ```

2. Enter your **Deepgram API Key**
3. Click **Connect to Meeting**
4. Allow microphone access
5. Start speaking - you'll see real-time AI suggestions!

### Option B: In-Zoom Mode

1. **Host your app on HTTPS** (required for Zoom):
   ```bash
   # Using ngrok for development
   ngrok http 8000
   ```

2. **Update Zoom App settings**:
   - Add your ngrok URL to "Redirect URL for Allow Listing"
   - Set "Home URL" to your dashboard URL

3. **Install the app** in Zoom:
   - Go to your app in Zoom Marketplace
   - Click "Install" for your account

4. **Start a Zoom meeting**:
   - Click "Apps" in meeting controls
   - Select "AI Interview Copilot"
   - The dashboard opens inside Zoom

## Step 5: Using the Dashboard

### Speaker Controls

- Click **"🎤 Recruiter Speaking"** when you (recruiter) are talking
- Click **"👤 Candidate Speaking"** when the candidate is talking
- Or use keyboard shortcuts:
  - Press **R** for Recruiter
  - Press **C** for Candidate

### What You'll See

| Panel | Content |
|-------|---------|
| **💡 Suggested Next Question** | AI-generated question to ask next |
| **🔍 Follow-up Probes** | Deeper questions based on responses |
| **📝 Live Transcript** | Real-time speech-to-text |
| **📋 Interview Notes** | Auto-generated notes (strengths, concerns) |
| **🎯 Skills Assessment** | Skills identified from conversation |
| **⏰ Reminders** | Mandatory HR questions, time reminders |

## Architecture Details

### Audio Pipeline

```
Browser Microphone (16kHz mono)
       │
       ▼
ScriptProcessorNode (4096 samples)
       │
       ▼
Float32Array → Int16Array (PCM conversion)
       │
       ▼
WebSocket to Deepgram
       │
       ▼
JSON Transcript Response
       │
       ▼
POST to Backend /sessions/{id}/transcript
       │
       ▼
AI Agents Process
       │
       ▼
WebSocket broadcast to dashboard
```

### Deepgram WebSocket Message Format

```json
// Sent to Deepgram (binary audio data)
Int16Array PCM audio samples

// Received from Deepgram
{
  "type": "Results",
  "channel_index": 0,
  "channel": {
    "alternatives": [
      {
        "transcript": "Hello, I have five years of experience...",
        "confidence": 0.92,
        "words": [
          {"word": "Hello", "start": 0.0, "end": 0.3, "speaker": 0},
          {"word": "I", "start": 0.4, "end": 0.5, "speaker": 0}
        ]
      }
    ]
  },
  "is_final": true
}
```

## Testing Checklist

- [ ] Backend running on http://localhost:8000
- [ ] Dashboard opens in browser
- [ ] Microphone access granted
- [ ] Deepgram API key entered
- [ ] "Connect to Meeting" clicked
- [ ] All status indicators show green
- [ ] Speaking produces transcript in dashboard
- [ ] AI suggestions appear after transcript

## Troubleshooting

### "Deepgram API Key Required"
- Make sure you entered your Deepgram API key in the dashboard
- Get one free at https://console.deepgram.com/

### "WebSocket connection failed"
- Check backend is running on correct port
- Verify firewall allows WebSocket connections
- Check browser console for specific errors

### "No transcript appearing"
- Check microphone is working in other apps
- Verify browser has microphone permission
- Check Deepgram status at https://status.deepgram.com/

### "No AI suggestions"
- Verify LLM API key (Groq or Anthropic) in backend .env
- Check backend logs for errors
- Ensure transcript is being sent to backend

## Production Deployment

### 1. Deploy Backend

```bash
# Build and deploy
docker build -t interview-copilot .
docker run -p 8000:8000 \
  -e GROQ_API_KEY=$GROQ_API_KEY \
  -e DEEPGRAM_API_KEY=$DEEPGRAM_API_KEY \
  -e REDIS_URL=$REDIS_URL \
  interview-copilot
```

### 2. Deploy Frontend

Upload `sdk-integration.html` to your HTTPS server.

### 3. Update Zoom App

1. Set production URLs in Zoom App settings
2. Request production approval from Zoom
3. Publish to Zoom Marketplace

## Cost Estimates

| Service | Free Tier | Paid |
|---------|-----------|------|
| Deepgram | $200 credits (~33 hours) | $0.0043/min |
| Groq | Free tier available | Pay-per-use |
| Redis | Local: Free | Cloud: $5/mo |
| Postgres | Local: Free | Cloud: $5/mo |

## Next Steps

1. Test with browser mode first
2. Customize job description and interview context
3. Adjust AI agent outputs to your needs
4. Deploy to production for real use