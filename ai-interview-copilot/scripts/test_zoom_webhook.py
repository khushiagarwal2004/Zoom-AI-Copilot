"""
Test script to verify Zoom webhook integration locally.

This script:
1. Starts a local HTTP server to receive webhooks
2. Shows you the exact webhook URL to use
3. Validates incoming webhook events

Usage:
    python scripts/test_zoom_webhook.py
    
Then use ngrok to expose:
    ngrok http 8000
"""

import json
import hashlib
import hmac
from http.server import HTTPServer, BaseHTTPRequestHandler


# Your Zoom webhook secret (from Zoom App settings)
WEBHOOK_SECRET = "your_webhook_secret_here"


class ZoomWebhookHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        # Read request body
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)
        
        # Parse JSON
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return
        
        event = payload.get("event", "")
        
        print(f"\n{'=' * 60}")
        print(f"🔔 Webhook Received: {event}")
        print(f"{'=' * 60}")
        
        # Handle endpoint validation
        if event == "endpoint.url_validation":
            plain_token = payload.get("payload", {}).get("plainToken", "")
            print(f"📋 Endpoint Validation Request")
            print(f"   Plain Token: {plain_token}")
            
            # Generate HMAC hash
            mac = hmac.new(
                WEBHOOK_SECRET.encode(),
                plain_token.encode(),
                hashlib.sha256,
            )
            encrypted_token = mac.hexdigest()
            
            print(f"   Encrypted Token: {encrypted_token}")
            print(f"\n✅ Zoom will accept this webhook endpoint!")
            
            # Send response
            response = {
                "plainToken": plain_token,
                "encryptedToken": encrypted_token,
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
            return
        
        # Handle other events
        print(f"📦 Payload:")
        print(json.dumps(payload, indent=2))
        
        # Send acknowledgment
        response = {"status": "received", "event": event}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(response).encode())


def main():
    # Start local server
    port = 8000
    server = HTTPServer(("0.0.0.0", port), ZoomWebhookHandler)
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           Zoom Webhook Test Server                           ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Local webhook URL:                                          ║
║  http://localhost:{port}/zoom/webhook                              ║
║                                                              ║
║  To test with Zoom, you need a public URL. Run:             ║
║                                                              ║
║    ngrok http {port}                                              ║
║                                                              ║
║  Then use the ngrok URL in Zoom App settings:               ║
║    https://your-ngrok-url.ngrok-free.app/zoom/webhook       ║
║                                                              ║
║  Press Ctrl+C to stop the server                             ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n\nServer stopped.")
        server.shutdown()


if __name__ == "__main__":
    main()