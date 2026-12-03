import os,json
from http.server import BaseHTTPRequestHandler
class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        ready=all(os.getenv(k) for k in ('SUPABASE_URL','SUPABASE_SERVICE_ROLE_KEY','CRON_SECRET'))
        self.send_response(200 if ready else 503)
        self.send_header('Content-Type','application/json'); self.end_headers()
        self.wfile.write(json.dumps({'configured':ready,'service':'wizkid-forecast-v2'}).encode())
