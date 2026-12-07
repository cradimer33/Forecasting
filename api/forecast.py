import os
import json
import hmac
import math
import warnings
from uuid import UUID

from collections import defaultdict
from http.server import BaseHTTPRequestHandler
from datetime import datetime

import requests
from statsmodels.tsa.arima.model import ARIMA


MODEL = "arima-1-0-0-v2"
LATEST = "baseline-latest-v1"
CONSTANT = "baseline-constant-v1"
ACTIVE = {"shapes", "colors", "alphabet", "directions"}


# ==========================================
# SUPABASE CONNECTION
# ==========================================

def request(method, table, params=None, data=None, prefer=None):

    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

    headers = {
        "apikey": key,
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json"
    }

    if prefer:
        headers["Prefer"] = prefer

    url = (
        os.environ["SUPABASE_URL"].rstrip("/")
        + "/rest/v1/"
        + table
    )

    response = requests.request(
        method,
        url,
        headers=headers,
        params=params,
        json=data,
        timeout=20
    )

    response.raise_for_status()

    return response.json() if response.content else None


# ==========================================
# DATABASE PAGINATION
# ==========================================

def rows(table, **params):

    result = []

    for offset in range(0, 100000, 500):

        page = request(
            "GET",
            table,
            {
                **params,
                "limit": 500,
                "offset": offset
            }
        )

        result.extend(page)

        if len(page) < 500:
            return result

    raise RuntimeError("Pagination limit exceeded")


def timestamp(value):

    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )


# ==========================================
# ARIMA FORECASTING
# ==========================================

def predict(scores, maximum):

    if len(set(scores)) == 1:
        return float(scores[-1])

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        fit = ARIMA(
            scores,
            order=(1, 0, 0)
        ).fit()

    if not fit.mle_retvals.get("converged", False):
        raise ValueError("Model did not converge")

    value = float(fit.forecast(steps=1)[0])

    if not math.isfinite(value):
        raise ValueError("Invalid forecast")

    return round(
        max(0, min(maximum, value)),
        2
    )


# ==========================================
# FORECASTING JOB
# ==========================================

def run(player_id=None):

    scope = {"player_id": "eq." + player_id} if player_id else {}

    minimum = max(
        5,
        int(os.getenv("MIN_TRAINING_SESSIONS", "5"))
    )

    levels = {
        row["level_id"]: row

        for row in rows(
            "game_levels",
            select="level_id,game_id,fixed_max_score",
            order="level_id"
        )

        if row["game_id"] in ACTIVE
        and row["fixed_max_score"]
    }

    groups = defaultdict(list)

    sessions = rows(
        "game_sessions",
        select=(
            "session_id,player_id,level_id,"
            "actual_score,max_score,"
            "started_at,ended_at"
        ),
        status="eq.completed",
        **scope,
        order="ended_at.asc,session_id.asc"
    )

    valid = {r["session_id"] for r in rows(
        "game_score_validation", select="session_id",
        validation_status="eq.MATCHED", order="session_id", **scope
    )}

    for session in sessions:

        level = levels.get(session["level_id"])

        if (
            level
            and session["session_id"] in valid
            and session["max_score"] == level["fixed_max_score"]
            and 0 <= session["actual_score"] <= session["max_score"]
        ):

            groups[
                (
                    session["player_id"],
                    session["level_id"]
                )
            ].append(session)

    existing = rows(
        "score_forecasts",
        select=(
            "forecast_id,player_id,level_id,"
            "source_session_id,actual_session_id,"
            "generated_at,model_version"
        ),
        order="forecast_id", **scope
    )

    keys = {
        (
            forecast["player_id"],
            forecast["level_id"],
            forecast["source_session_id"],
            forecast["model_version"]
        )
        for forecast in existing
    }

    validated = 0
    created = 0
    waiting = 0
    failed = 0

    # ======================================
    # VALIDATE PREVIOUS FORECASTS
    # ======================================

    for forecast in existing:

        if (
            forecast["actual_session_id"]
            or forecast["model_version"] not in {MODEL, LATEST, CONSTANT}
        ):
            continue

        group = groups.get(
            (
                forecast["player_id"],
                forecast["level_id"]
            ),
            []
        )

        source = next(
            (
                session for session in group

                if session["session_id"]
                == forecast["source_session_id"]
            ),
            None
        )

        if not source:
            continue

        eligible = [
            session for session in group

            if timestamp(session["started_at"])
            >= timestamp(forecast["generated_at"])

            and timestamp(session["ended_at"])
            > timestamp(source["ended_at"])
        ]

        if eligible:

            request(
                "PATCH",
                "score_forecasts",
                {
                    "forecast_id": "eq." + forecast["forecast_id"],
                    "actual_session_id": "is.null"
                },
                {
                    "actual_session_id": min(eligible, key=lambda r: (timestamp(r["started_at"]), timestamp(r["ended_at"]), r["session_id"]))["session_id"]
                }
            )

            validated += 1

    # ======================================
    # GENERATE NEW FORECASTS
    # ======================================

    for (player, level), group in groups.items():

        latest = group[-1]
        scores = [session["actual_score"] for session in group[-100:]]
        if any((player, level, latest["session_id"], m) in keys
               for m in (MODEL, LATEST, CONSTANT)):
            continue
        if len(scores) < minimum:
            waiting += 1
            value, version = float(scores[-1]), LATEST
        elif len(set(scores)) == 1:
            value, version = float(scores[-1]), CONSTANT
        else:
            try:
                value, version = predict(scores, levels[level]["fixed_max_score"]), MODEL
            except Exception:
                failed += 1
                value, version = float(scores[-1]), LATEST

        request(
            "POST",
            "score_forecasts",
            {
                "on_conflict": (
                    "player_id,level_id,"
                    "source_session_id,model_version"
                )
            },
            {
                "player_id": player,
                "level_id": level,
                "source_session_id": latest["session_id"],
                "predicted_score": value,
                "model_version": version,
                "training_count": len(scores)
            },
            "resolution=ignore-duplicates,return=minimal"
        )

        created += 1

    return {
        "created": created,
        "validated": validated,
        "waiting_groups": waiting,
        "model_failures": failed,
        "minimum_sessions": minimum
    }


# ==========================================
# VERCEL API HANDLER
# ==========================================

class handler(BaseHTTPRequestHandler):

    def do_POST(self):
        authorization = self.headers.get("Authorization", "")
        if not authorization.startswith("Bearer "):
            return self.reply(401, {"error": "Unauthorized"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024:
                return self.reply(400, {"error": "Invalid request size"})
            body = json.loads(self.rfile.read(length))
            player = str(UUID(body["player_id"]))
        except (ValueError, TypeError, KeyError):
            return self.reply(400, {"error": "Invalid learner ID"})
        try:
            auth = requests.get(
                os.environ["SUPABASE_URL"].rstrip("/") + "/auth/v1/user",
                headers={"apikey": os.environ["SUPABASE_SERVICE_ROLE_KEY"],
                         "Authorization": authorization}, timeout=10)
            if auth.status_code in (400, 401, 403):
                return self.reply(401, {"error": "Unauthorized"})
            auth.raise_for_status()
            owner = str(UUID(auth.json()["id"]))
            profiles = request("GET", "learner_profiles", {
                "select": "player_id", "player_id": "eq." + player,
                "owner_id": "eq." + owner, "limit": 1})
            if not profiles:
                return self.reply(403, {"error": "Learner not owned by caller"})
            self.reply(200, run(player))
        except Exception as error:
            print("Scoped forecast failed:", type(error).__name__, flush=True)
            self.reply(500, {"error": "Forecast job failed"})

    def do_GET(self):

        secret = os.getenv("CRON_SECRET", "")

        authorization = self.headers.get(
            "Authorization",
            ""
        )

        matches = bool(secret) and hmac.compare_digest(
            authorization.encode("utf-8"),
            ("Bearer " + secret).encode("utf-8")
        )

        if not matches:

            return self.reply(
                401,
                {"error": "Unauthorized"}
            )

        try:

            self.reply(200, run())

        except Exception as error:

            print(
                "Forecast job failed:",
                type(error).__name__,
                flush=True
            )

            self.reply(
                500,
                {
                    "error": "Forecast job failed; check deployment logs"
                }
            )

    def reply(self, status, body):

        self.send_response(status)

        self.send_header(
            "Content-Type",
            "application/json"
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.end_headers()

        self.wfile.write(
            json.dumps(body).encode("utf-8")
        )
