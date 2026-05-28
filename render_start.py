import asyncio
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import bot  # Import bot.py

class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain")
        self.end_headers()
        self.wfile.write(b"OK - Bot is running!")

    def log_message(self, format, *args):
        # Tắt log request để tránh làm rác terminal
        return

def run_health_server():
    # Render sẽ cấp một cổng ngẫu nhiên qua biến môi trường PORT
    port = int(os.environ.get("PORT", 8080))
    server = HTTPServer(("0.0.0.0", port), HealthCheckHandler)
    print(f"[Render Health Check] HTTP Server running on port {port}")
    server.serve_forever()

if __name__ == "__main__":
    # Chạy HTTP Server ở background thread để tránh block Discord Bot
    print("[Render Health Check] Starting health check server...")
    threading.Thread(target=run_health_server, daemon=True).start()
    
    # Khởi chạy Discord Bot chính
    print("[Discord Bot] Starting bot...")
    asyncio.run(bot.main())
