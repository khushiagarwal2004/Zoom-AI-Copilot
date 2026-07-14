# Zoom Real-Time Integration Setup Guide

This guide explains how to set up real-time Zoom integration with the AI Interview Copilot.

## Overview

The integration uses two main approaches:

1. **Zoom RTMS (Real-Time Media Streaming)** - For real-time audio streaming
2. **Zoom Webhooks** - For meeting events (started, ended, participant joined)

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

## Step 1: Create a Zoom Server-to-Server OAuth App

1. Go to [Zoom App Marketplace](https://marketplace.zoom.us/)
2. Click **Develop** → **Build App**
3. Choose **Server-to-Server OAuth**
4. Fill in app details:
   - App Name: "AI Interview Copilot"
   - Company Name: Your company
   - Developer Contact: Your email

5. Copy the credentials:
   - **Account ID** → `ZOOM_ACCOUNT_ID`
   - **Client ID** → `ZOOM_CLIENT_ID`
   - **Client Secret** → `ZOOM_CLIENT_SECRET`

6. Add the following **Scopes**:
   - `meeting:read` - View meeting details
   - `meeting:write` - Manage meetings
   - `recording:read` - Access recordings
   - `user:read` - Read user info

## Step 2: Enable Webhooks

1. In your Zoom App, go to **Feature** → **Event Subscriptions**
2. Click **Add Event Subscription**
3. Set your webhook endpoint:
   ```
   https://your-domain.com/zoom/webhook
   ```
4. Generate a **Verification Token** → `ZOOM_VERIFICATION_TOKEN`
5. Generate a **Secret Token** → `ZOOM_WEBHOOK_SECRET`
6. Subscribe to these events:
   - `meeting.started`
   - `meeting.ended`
   - `meeting.participant_joined`
   - `meeting.participant_left`
   - `recording.completed`

## Step 3: Enable RTMS (Real-Time Media Streaming)

> **Note**: RTMS is a premium feature. Contact Zoom Sales to enable it for your account.

1. In your Zoom App, enable **Real-Time Media Streaming**
2. Set the RTMS callback URL:
   ```
   https://your-domain.com/zoom/rtms
   ```
3. Select the data you want to receive:
   - Audio (required for transcription)
   - Video (optional)
   - Transcript (if using Zoom's built-in transcription)

## Step 4: Configure Environment Variables

Add these to your `.env` file:

```env
# Zoom Integration
ZOOM_ACCOUNT_ID=your_account_id
ZOOM_CLIENT_ID=your_client_id
ZOOM_CLIENT_SECRET=your_client_secret
ZOOM_WEBHOOK_SECRET=your_webhook_secret
ZOOM_VERIFICATION_TOKEN=your_verification_token

# Deepgram (for STT)
DEEPGRAM_API_KEY=your_deepgram_api_key
```

## Step 5: Expose Your Local Server (Development)

For local development, use ngrok or similar to expose your server:

```bash
# Install ngrok
brew install ngrok  # macOS
# or download from https://ngrok.com

# Expose your local server
ngrok http 8000
```

Use the ngrok URL for your webhook endpoints:
```
https://abc123.ngrok.io/zoom/webhook
https://abc123.ngrok.io/zoom/rtms
```

## Step 6: Test the Integration

### Test Webhook Endpoint

```bash
# Your endpoint will respond to Zoom's validation request
# Check the logs after adding the webhook URL in Zoom
curl -X POST https://your-domain.com/zoom/webhook \
  -H "Content-Type: application/json" \
  -d '{"event": "endpoint.url_validation", "payload": {"plainToken": "test123"}}'
```

### Start a Test Meeting

1. Start a Zoom meeting with the account that authorized the app
2. Check your server logs for webhook events
3. The `/health` endpoint should show `zoom_integration: true` when configured

```bash
curl https://your-domain.com/health
# Response:
# {
#   "status": "ok",
#   "features": {
#     "zoom_integration": true
#   }
# }
```

## API Endpoints

### Webhook Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/zoom/webhook` | POST | Receive Zoom webhook events |
| `/zoom/rtms` | POST | Receive RTMS audio stream events |

### Meeting Management

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/zoom/meeting/{meeting_id}` | GET | Get meeting details |
| `/zoom/meeting/{meeting_id}/participants` | GET | Get live participants |
| `/zoom/meeting/{meeting_id}/start-rtms` | POST | Manually start RTMS |

### Example: Start RTMS Manually

```bash
curl -X POST https://your-domain.com/zoom/meeting/123456789/start-rtms
```

Response:
```json
{
  "status": "started",
  "session_id": "abc123-def456",
  "meeting_id": "123456789",
  "meeting_topic": "Interview with Candidate"
}
```

## Data Flow

1. **Meeting Starts**: Zoom sends `meeting.started` webhook
2. **RTMS Activates**: Zoom sends `meeting.rtms_start` with connection URLs
3. **Audio Streaming**: 
   - Backend connects to Zoom's WebSocket media channel
   - Audio is forwarded to Deepgram for real-time transcription
   - Transcripts are processed through AI agents
4. **Results**: Suggestions appear in the dashboard via WebSocket

## Troubleshooting

### Webhook Validation Fails

Check that your `ZOOM_WEBHOOK_SECRET` matches the secret token in Zoom App settings.

### RTMS Not Working

1. Verify RTMS is enabled for your Zoom account
2. Check that the callback URL is accessible from the internet
3. Ensure your WebSocket connections are stable

### No Audio Received

1. Verify Deepgram API key is configured
2. Check that meeting has audio (not video-only)
3. Ensure participants are unmuted

## Security Considerations

1. **Always verify webhook signatures** using the secret token
2. **Use HTTPS** for all webhook endpoints
3. **Store credentials securely** (use secrets manager in production)
4. **Limit API scopes** to only what's needed
5. **Rotate secrets** periodically

## Production Deployment

For production, ensure:

1. Use a proper domain with SSL certificate
2. Deploy behind a reverse proxy (nginx, Traefik)
3. Set up proper authentication for the dashboard
4. Use environment variables or secrets manager for credentials
5. Enable request logging for debugging

```yaml
# Example docker-compose production config
services:
  api:
    environment:
      - ZOOM_ACCOUNT_ID=${ZOOM_ACCOUNT_ID}
      - ZOOM_CLIENT_ID=${ZOOM_CLIENT_ID}
      - ZOOM_CLIENT_SECRET=${ZOOM_CLIENT_SECRET}
      - ZOOM_WEBHOOK_SECRET=${ZOOM_WEBHOOK_SECRET}
    labels:
      - "traefik.enable=true"
      - "traefik.http.routers.api.rule=Host(`api.your-domain.com`)"
      - "traefik.http.routers.api.tls.certresolver=letsencrypt"
```

## Alternative: Zoom Apps SDK

If you want in-meeting UI, you can also use the Zoom Apps SDK:

```javascript
// In your frontend
import { ZoomApp } from '@zoom/app-sdk';

const app = new ZoomApp();

// Listen for events
app.on('meeting.start', (event) => {
  console.log('Meeting started', event);
});

// Get meeting context
const context = await app.getMeetingContext();
```

For more details, see the [Zoom Apps SDK documentation](https://developers.zoom.us/docs/zoom-apps/).