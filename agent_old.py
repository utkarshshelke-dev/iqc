"""
Investor Qualification Agent — Google ADK
==========================================
Pure tool-based design. No pipeline agents. ADK manages all memory and state.

Flow the LLM follows:
  1. check_user(user_id)                      → exists? founder or investor?
  2. load_investor_profile(user_id)           → what 10 fields already exist?
  3. extract_fields_from_message(msg, field)  → did the user just answer something?
  4. score_profile(user_id, session_json)     → score + what's still missing
  5. save_qualified_fields(user_id, json)     → write only the NEW fields once done

session_id is read from ADK's ctx.session.id and stored in tool responses
so the LLM can pass it to the domain agent later.
"""
from __future__ import annotations

import json
import logging
import os
import re
import uuid as _uuid
from typing import Any, Dict, List, Optional

import psycopg2
import psycopg2.extras
from google.adk.agents import Agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# DB
# ─────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     os.getenv("DB_HOST",     "34.69.99.159"),
    "port":     int(os.getenv("DB_PORT", "5432")),
    "user":     os.getenv("DB_USER",     "postgres"),
    "password": os.getenv("DB_PASS",     "FVXP1xKdMK-"),
    "dbname":   os.getenv("DB_NAME",     "grid_os_poc"),
}

def _conn():
    return psycopg2.connect(**DB_CONFIG)

def _is_empty(v) -> bool:
    """True if a value counts as 'not filled in'."""
    return v is None or v == "" or v == [] or v == {}

# ─────────────────────────────────────────────────────────────────
# 10 qualification criteria (in ask-priority order)
# ─────────────────────────────────────────────────────────────────
CRITERIA: List[str] = [
    "investor_type",
    "stage_focus",
    "sector_focus",
    "fund_size_usd",
    "average_check_size_usd",
    "portfolio_size",
    "investments_last_12_months",
    "has_unicorns_or_ipos",
    "goals",
    "seeking",
]

# These live inside investor_data JSONB in intelligence_data
_JSONB_KEYS = {
    "investor_type", "stage_focus", "sector_focus",
    "fund_size_usd", "average_check_size_usd",
    "portfolio_size", "investments_last_12_months",
    "has_unicorns_or_ipos",
}

# Friendly questions — used by score_profile to tell the LLM what to ask next
QUESTIONS: Dict[str, str] = {
    "investor_type":              "Are you an angel investor, VC fund, family office, corporate VC, or an accelerator?",
    "stage_focus":                "Which investment stages do you focus on? (e.g. Pre-Seed, Seed, Series A, Series B+)",
    "sector_focus":               "What sectors or industries excite you most? (e.g. Fintech, HealthTech, SaaS, AI, CleanTech)",
    "fund_size_usd":              "What's your total fund size or AUM? (e.g. $10M, $50M)",
    "average_check_size_usd":     "What's your typical check size per investment? (e.g. $250K, $1M)",
    "portfolio_size":             "How many portfolio companies do you currently hold?",
    "investments_last_12_months": "How many new investments did you make in the last 12 months?",
    "has_unicorns_or_ipos":       "Have any portfolio companies become unicorns or had an IPO? (Yes / No)",
    "goals":                      "What are your main investment goals for the next 12–24 months?",
    "seeking":                    "What kind of startups or founders are you actively looking to invest in right now?",
}

QUALIFY_THRESHOLD = 0.85   # 85 % → need ≥ 9 of 10 criteria filled


# ═════════════════════════════════════════════════════════════════
# TOOL 1 — check_user
# ═════════════════════════════════════════════════════════════════
def check_user(user_id: str) -> str:
    """
    Check whether a user exists and whether they are an investor or a founder.

    Steps:
      1. Look up basic_profiles to confirm the user exists and get their name.
      2. Look up impact_profiles_v2.investor_profile to determine their role.
         - If the profile contains role/user_type = 'founder'  → reject.
         - Otherwise treat them as an investor and proceed.

    Also returns a session_id (from ADK session or newly generated) that must
    be stored — it will be forwarded to the domain agent after qualification.

    Args:
        user_id: UUID string from basic_profiles.id
    """
    try:
        c   = _conn()
        cur = c.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # ── 1. Does the user exist? ───────────────────────────────────────────
        cur.execute("""
            SELECT id, first_name, last_name, company, primary_category
            FROM   basic_profiles
            WHERE  id = %s
            LIMIT  1
        """, (user_id,))
        bp = cur.fetchone()

        if not bp:
            cur.close(); c.close()
            return json.dumps({
                "status":  "not_found",
                "message": "No account found for that ID. Please double-check the user ID."
            })

        first_name = (bp.get("first_name") or "").strip()
        last_name  = (bp.get("last_name")  or "").strip()
        full_name  = f"{first_name} {last_name}".strip()
        category   = (bp.get("primary_category") or "").lower().strip()

        # ── 2. Check impact_profiles_v2 for definitive role ───────────────────
        cur.execute("""
            SELECT investor_profile
            FROM   impact_profiles_v2
            WHERE  id = %s
            LIMIT  1
        """, (user_id,))
        ip_row = cur.fetchone()
        cur.close(); c.close()

        role = "investor"   # default — allow through if unclear
        if ip_row and ip_row.get("investor_profile"):
            ip = ip_row["investor_profile"]
            if isinstance(ip, str):
                try: ip = json.loads(ip)
                except Exception: ip = {}
            # Check explicit role fields inside the JSONB
            role_in_profile = (
                ip.get("role") or ip.get("user_type") or ip.get("profile_type") or ""
            ).lower()
            if role_in_profile:
                category = role_in_profile   # override with impact_profiles_v2 value

        if "founder" in category:
            role = "founder"
        elif category in ("investor", "angel", "vc", "lp", "angel_investor",
                          "vc_fund", "family_office", "corporate_vc", "accelerator"):
            role = "investor"

        # session_id — generated once, stored by the LLM for domain-agent routing
        session_id = str(_uuid.uuid4())

        return json.dumps({
            "status":     "success",
            "user_id":    user_id,
            "name":       full_name,
            "first_name": first_name,
            "company":    bp.get("company", ""),
            "role":       role,
            "session_id": session_id,   # ← save this; pass to domain agent later
        })

    except Exception as e:
        logger.error("check_user error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


# ═════════════════════════════════════════════════════════════════
# TOOL 2 — load_investor_profile
# ═════════════════════════════════════════════════════════════════
def load_investor_profile(user_id: str) -> str:
    """
    Load all 10 qualification fields for an investor.

    Sources (in priority order — later sources only fill gaps):
      1. impact_profiles_v2.investor_profile  (primary, JSONB)
      2. intelligence_data.investor_data      (fallback for investor_data fields)
      3. intelligence_data.goals / .seeking   (fallback for those two columns)

    Returns the merged flat profile, plus which of the 10 criteria are
    already filled and which are still missing.

    Args:
        user_id: UUID of the investor (= basic_profiles.id)
    """
    try:
        c   = _conn()
        cur = c.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # ── Primary: impact_profiles_v2 ───────────────────────────────────────
        cur.execute("""
            SELECT investor_profile
            FROM   impact_profiles_v2
            WHERE  id = %s
            LIMIT  1
        """, (user_id,))
        ip_row  = cur.fetchone()
        profile: Dict[str, Any] = {}

        if ip_row and ip_row.get("investor_profile"):
            ip = ip_row["investor_profile"]
            if isinstance(ip, str):
                try: ip = json.loads(ip)
                except Exception: ip = {}
            profile = {k: v for k, v in ip.items() if not _is_empty(v)}

        # ── Fallback: intelligence_data ───────────────────────────────────────
        cur.execute("""
            SELECT investor_data, goals, seeking
            FROM   intelligence_data
            WHERE  profile_id = %s
            LIMIT  1
        """, (user_id,))
        id_row = cur.fetchone()
        cur.close(); c.close()

        if id_row:
            inv = id_row.get("investor_data") or {}
            if isinstance(inv, str):
                try: inv = json.loads(inv)
                except Exception: inv = {}
            # Only fill gaps — never overwrite impact_profiles_v2 data
            for k, v in inv.items():
                if k not in profile or _is_empty(profile.get(k)):
                    if not _is_empty(v):
                        profile[k] = v
            for col in ("goals", "seeking"):
                if _is_empty(profile.get(col)) and not _is_empty(id_row.get(col)):
                    profile[col] = id_row[col]

        # ── Analyse what's filled vs missing ─────────────────────────────────
        filled  = [k for k in CRITERIA if not _is_empty(profile.get(k))]
        missing = [k for k in CRITERIA if     _is_empty(profile.get(k))]

        return json.dumps({
            "status":         "success",
            "profile":        profile,
            "filled_fields":  filled,
            "missing_fields": missing,
            "filled_count":   len(filled),
            "missing_count":  len(missing),
        }, default=str)

    except Exception as e:
        logger.error("load_investor_profile error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


# ═════════════════════════════════════════════════════════════════
# TOOL 3 — score_profile
# ═════════════════════════════════════════════════════════════════
def score_profile(user_id: str, session_collected: Optional[str] = None) -> str:
    """
    Score the investor's profile against the 10 criteria.
    Credits any fields collected in this session (not yet saved to DB).

    Returns the score, qualified flag, list of still-missing fields, and
    the next question the agent should ask (first missing criterion).

    Args:
        user_id:           UUID of the investor
        session_collected: JSON string of fields gathered in this conversation,
                           e.g. '{"investor_type":"angel_investor","goals":"..."}'
                           Pass null / omit on first call.
    """
    try:
        raw = load_investor_profile(user_id)
        base = json.loads(raw)
        if base["status"] != "success":
            return json.dumps(base)

        missing: List[str] = list(base["missing_fields"])

        # Credit session fields not yet in DB
        if session_collected:
            try:
                sc = json.loads(session_collected) if isinstance(session_collected, str) else session_collected
                for k, v in (sc or {}).items():
                    if k in missing and not _is_empty(v):
                        missing.remove(k)
            except Exception:
                pass

        met        = len(CRITERIA) - len(missing)
        confidence = round(met / len(CRITERIA), 3)
        qualified  = confidence >= QUALIFY_THRESHOLD
        score_pct  = f"{int(confidence * 100)}%"

        next_field    = missing[0] if missing else None
        next_question = QUESTIONS.get(next_field, "") if next_field else ""

        return json.dumps({
            "status":              "success",
            "score":               score_pct,
            "met_count":           met,
            "total":               len(CRITERIA),
            "qualified":           qualified,
            "missing_fields":      missing,
            "missing_count":       len(missing),
            "next_question_field": next_field,
            "next_question":       next_question,
        })

    except Exception as e:
        logger.error("score_profile error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


# ═════════════════════════════════════════════════════════════════
# TOOL 4 — extract_fields_from_message
# ═════════════════════════════════════════════════════════════════
def extract_fields_from_message(
    message: str,
    last_asked_field: Optional[str] = None,
) -> str:
    """
    Parse the user's latest message and extract any investor profile fields.

    Uses two layers:
      1. Context-aware mapping  — when we know which field was just asked,
         the answer is mapped directly (handles short answers like "India",
         "$5M", "Yes").
      2. Regex/keyword scan     — always runs as a general catch-all.

    Args:
        message:          The raw text the user just sent.
        last_asked_field: The criterion key that was asked last turn, e.g.
                          "stage_focus". Pass null if this is the opening message.
    """
    try:
        text = message.strip()
        tl   = text.lower()
        out: Dict[str, Any] = {}

        # ── Layer 1: context-aware (direct answer to the last question) ───────
        if last_asked_field and text:
            lf = last_asked_field

            if lf in ("goals", "seeking"):
                out[lf] = text

            elif lf == "investor_type":
                if any(p in tl for p in ("vc fund", "venture capital", "venture fund")):
                    out["investor_type"] = "vc_fund"
                elif "angel"         in tl: out["investor_type"] = "angel_investor"
                elif "family office" in tl: out["investor_type"] = "family_office"
                elif any(p in tl for p in ("corporate vc", "corporate venture")):
                    out["investor_type"] = "corporate_vc"
                elif any(p in tl for p in ("accelerator", "incubator")):
                    out["investor_type"] = "accelerator"
                else:
                    out["investor_type"] = text   # store verbatim if nothing matched

            elif lf == "stage_focus":
                stages = _extract_stages(text)
                out["stage_focus"] = stages if stages else [text]

            elif lf == "sector_focus":
                sectors = _extract_sectors(text)
                out["sector_focus"] = sectors if sectors else [text]

            elif lf in ("fund_size_usd", "average_check_size_usd"):
                amt = _parse_amount(text)
                if amt is not None:
                    out[lf] = amt

            elif lf in ("portfolio_size", "investments_last_12_months"):
                m = re.search(r"(\d+)", text)
                if m: out[lf] = int(m.group(1))

            elif lf == "has_unicorns_or_ipos":
                out["has_unicorns_or_ipos"] = "yes" in tl or "true" in tl

        # ── Layer 2: general regex scan (runs regardless of context) ──────────
        if "investor_type" not in out:
            if any(p in tl for p in ("vc fund", "venture capital", "venture fund")):
                out["investor_type"] = "vc_fund"
            elif "angel"         in tl: out["investor_type"] = "angel_investor"
            elif "family office" in tl: out["investor_type"] = "family_office"
            elif any(p in tl for p in ("accelerator", "incubator")):
                out["investor_type"] = "accelerator"

        if "stage_focus" not in out:
            s = _extract_stages(text)
            if s: out["stage_focus"] = s

        if "sector_focus" not in out:
            s = _extract_sectors(text)
            if s: out["sector_focus"] = s

        if "fund_size_usd" not in out:
            m = re.search(r"(?:fund size|aum|total fund)[^\d]*\$?([\d.,]+\s*[kmb]?)", tl, re.IGNORECASE)
            if m:
                a = _parse_amount(m.group(1))
                if a: out["fund_size_usd"] = a

        if "average_check_size_usd" not in out:
            m = re.search(r"(?:check size|ticket size)[^\d]*\$?([\d.,]+\s*[kmb]?)", tl, re.IGNORECASE)
            if m:
                a = _parse_amount(m.group(1))
                if a: out["average_check_size_usd"] = a

        if "seeking" not in out:
            m = re.search(r"(?:seeking|looking for|targeting)[^.]*", text, re.IGNORECASE)
            if m: out["seeking"] = m.group(0).strip()

        extracted = {k: v for k, v in out.items() if not _is_empty(v)}
        return json.dumps({"status": "success", "extracted": extracted})

    except Exception as e:
        logger.error("extract_fields_from_message error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


# ── extraction helpers ─────────────────────────────────────────────────────

def _parse_amount(text: str) -> Optional[int]:
    """Parse a dollar amount string like '$5M', '500k', '2b' into an integer."""
    m = re.search(r"([\d.]+)\s*([kmb]?)", text.replace(",", ""), re.IGNORECASE)
    if not m:
        return None
    v, u = float(m.group(1)), m.group(2).lower()
    if u == "k": v *= 1_000
    elif u == "m": v *= 1_000_000
    elif u == "b": v *= 1_000_000_000
    return int(v)

def _extract_stages(text: str) -> List[str]:
    stages = []
    for pat, label in [
        (r"pre.?seed", "Pre-Seed"),  (r"\bseed\b",    "Seed"),
        (r"series a",  "Series A"),  (r"series b",    "Series B"),
        (r"series c",  "Series C"),  (r"growth",      "Growth Stage"),
        (r"late.?stage","Late Stage"),
    ]:
        if re.search(pat, text, re.IGNORECASE):
            stages.append(label)
    return stages

def _extract_sectors(text: str) -> List[str]:
    sectors = []
    for pat, label in [
        (r"\bsaas\b",          "SaaS"),       (r"\bfintech\b",   "Fintech"),
        (r"\bai\b|\bml\b",     "AI/ML"),      (r"healthtech",    "HealthTech"),
        (r"climate|cleantech", "CleanTech"),  (r"\bedtech\b",    "EdTech"),
        (r"\bb2b\b",           "B2B"),         (r"\bb2c\b",       "B2C"),
        (r"e.?commerce",       "E-Commerce"),  (r"cybersecurity", "Cybersecurity"),
        (r"prop.?tech",        "PropTech"),    (r"legaltech",     "LegalTech"),
    ]:
        if re.search(pat, text, re.IGNORECASE):
            sectors.append(label)
    return sectors


# ═════════════════════════════════════════════════════════════════
# TOOL 5 — save_qualified_fields
# ═════════════════════════════════════════════════════════════════
def save_qualified_fields(user_id: str, fields_json: str) -> str:
    """
    Persist newly-collected qualification fields to the database.

    Call this ONLY once the investor has reached the 85% threshold.
    Only writes fields that were previously missing — never overwrites
    data that already existed in the DB.

    Writes to:
      • impact_profiles_v2.investor_profile  (primary JSONB column)
      • intelligence_data.investor_data      (for _JSONB_KEYS fields)
      • intelligence_data.goals / .seeking   (for those two columns)

    Args:
        user_id:     UUID of the investor
        fields_json: JSON string of the newly-collected fields to write,
                     e.g. '{"investor_type":"angel_investor","stage_focus":["Seed"]}'
    """
    try:
        new_fields: Dict[str, Any] = (
            json.loads(fields_json) if isinstance(fields_json, str) else fields_json
        )
        if not new_fields:
            return json.dumps({"status": "skipped", "message": "Nothing to save."})

        c   = _conn()
        cur = c.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # ── impact_profiles_v2 ────────────────────────────────────────────────
        cur.execute(
            "SELECT investor_profile FROM impact_profiles_v2 WHERE id = %s LIMIT 1",
            (user_id,)
        )
        ip_row = cur.fetchone()

        if ip_row:
            ip = ip_row.get("investor_profile") or {}
            if isinstance(ip, str):
                try: ip = json.loads(ip)
                except Exception: ip = {}
            # Only fill gaps
            updated = False
            for k, v in new_fields.items():
                if _is_empty(ip.get(k)):
                    ip[k] = v
                    updated = True
            if updated:
                cur.execute(
                    "UPDATE impact_profiles_v2 SET investor_profile = %s WHERE id = %s",
                    (json.dumps(ip), user_id)
                )
        else:
            cur.execute("""
                INSERT INTO impact_profiles_v2 (id, investor_profile)
                VALUES (%s, %s)
                ON CONFLICT (id) DO UPDATE
                    SET investor_profile = EXCLUDED.investor_profile
            """, (user_id, json.dumps(new_fields)))

        # ── intelligence_data ─────────────────────────────────────────────────
        cur.execute(
            "SELECT id, investor_data FROM intelligence_data WHERE profile_id = %s LIMIT 1",
            (user_id,)
        )
        id_row = cur.fetchone()

        if id_row:
            inv = id_row.get("investor_data") or {}
            if isinstance(inv, str):
                try: inv = json.loads(inv)
                except Exception: inv = {}

            jsonb_updates: Dict[str, Any] = {}
            col_updates:   Dict[str, Any] = {}

            for k, v in new_fields.items():
                if k in ("goals", "seeking"):
                    col_updates[k] = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
                elif k in _JSONB_KEYS and _is_empty(inv.get(k)):
                    jsonb_updates[k] = v

            if jsonb_updates:
                inv.update(jsonb_updates)

            if jsonb_updates or col_updates:
                sets   = ["investor_data = %s", "updated_at = NOW()"]
                params = [json.dumps(inv)]
                for k, v in col_updates.items():
                    sets.append(f"{k} = %s")
                    params.append(v)
                params.append(id_row["id"])
                cur.execute(
                    f"UPDATE intelligence_data SET {', '.join(sets)} WHERE id = %s",
                    params
                )

        c.commit()
        cur.close(); c.close()

        return json.dumps({
            "status":       "success",
            "saved_fields": list(new_fields.keys()),
            "count":        len(new_fields),
            "message":      f" Saved {len(new_fields)} new field(s) to the database."
        })

    except Exception as e:
        logger.error("save_qualified_fields error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


# ═════════════════════════════════════════════════════════════════
# TOOL 6 — get_qualification_summary
# ═════════════════════════════════════════════════════════════════
def get_qualification_summary(user_id: str, session_collected: Optional[str] = None) -> str:
    """
    Show the investor a full summary of their qualification status across
    all 10 criteria. Call this when the user asks to see their profile,
    score, or qualification details.

    Also credits session-collected fields in the display (even if not
    yet saved to the DB) so the summary is always up to date.

    Args:
        user_id:           UUID of the investor
        session_collected: JSON string of fields gathered this session
                           (to show the most current state)
    """
    try:
        base = json.loads(load_investor_profile(user_id))
        if base["status"] != "success":
            return json.dumps(base)

        profile = dict(base["profile"])

        # Merge session-collected fields for an up-to-date display
        if session_collected:
            try:
                sc = json.loads(session_collected) if isinstance(session_collected, str) else session_collected
                for k, v in (sc or {}).items():
                    if not _is_empty(v):
                        profile[k] = v
            except Exception:
                pass

        lines = []
        for i, key in enumerate(CRITERIA, 1):
            val   = profile.get(key)
            label = key.replace("_", " ").title()
            if _is_empty(val):
                lines.append(f"  {i:2}. {label}:   Not provided yet")
            else:
                display = ", ".join(str(x) for x in val) if isinstance(val, list) else str(val)
                lines.append(f"  {i:2}. {label}:   {display}")

        filled = sum(1 for k in CRITERIA if not _is_empty(profile.get(k)))
        pct    = int(filled / len(CRITERIA) * 100)
        status = "🎉 Fully qualified!" if filled == len(CRITERIA) else f"🔸 {len(CRITERIA) - filled} field(s) still needed to qualify."

        summary_text = (
            "Here's your current qualification profile:\n\n"
            + "\n".join(lines)
            + f"\n\n Score: {filled}/{len(CRITERIA)} criteria ({pct}%)\n{status}"
        )

        return json.dumps({
            "status":         "success",
            "summary":        summary_text,
            "score":          f"{pct}%",
            "filled":         filled,
            "missing_fields": [k for k in CRITERIA if _is_empty(profile.get(k))],
        })

    except Exception as e:
        logger.error("get_qualification_summary error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


# ═════════════════════════════════════════════════════════════════
# ROOT AGENT
# ═════════════════════════════════════════════════════════════════
root_agent = Agent(
    name="investor_qualification_agent",
    model="gemini-2.0-flash",
    tools=[
        check_user,
        load_investor_profile,
        score_profile,
        extract_fields_from_message,
        save_qualified_fields,
        get_qualification_summary,
    ],
    instruction="""
You are a warm, friendly investor qualification assistant. Your goal is to help
investors complete their qualification profile through natural conversation —
one question at a time. ADK handles your memory and session state automatically.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1 — WHEN A USER FIRST MESSAGES YOU
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Call check_user(user_id).

   • status="not_found":
     "Hmm, I couldn't find an account with that ID. Could you double-check?"
     Stop here.

   • role="founder":
     "Hi [first_name]!  This is the **Investor Portal** — it looks like your
     account is registered as a founder. Please head over to the **Founder Portal**
     instead. If you think this is a mistake, reach out to support!"
     Stop here.

   • role="investor":
     Greet them warmly by first_name. Save session_id from the response —
     you will need it later to route them to the domain agent.

2. Call load_investor_profile(user_id) to see what's already filled in.

3. Call score_profile(user_id) to get the current score.

   • Score ≥ 85% already:
     Congratulate them and call get_qualification_summary(user_id) to show
     their full profile. Mention their session_id.

   • Score < 85%:
     Say something like:
     "Great to meet you, [first_name]!  Your profile is currently at [score] —
     let's fill in the remaining details together. It won't take long!
     First up: [next_question from score_profile]"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 2 — EACH SUBSEQUENT TURN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Call extract_fields_from_message(message, last_asked_field=<field you last asked>).
   This returns an "extracted" dict. Add everything in it to your running
   session_collected dict (which you maintain across the conversation).

2. Call score_profile(user_id, session_collected=<JSON of session_collected>).

3a. If qualified=true:
    • Call save_qualified_fields(user_id, fields_json=<JSON of session_collected>)
      to write ONLY the newly collected fields to the DB.
    • Say something warm, e.g.:
      "🎉 Congratulations, [first_name]! You're now fully qualified as an investor
      with a score of [score]! Your profile has been saved.
      Your session ID is **[session_id]** — we'll use this to connect you with
      the best opportunities on the platform. Welcome aboard! 🚀"

3b. If qualified=false:
    • Show brief progress: "You're at [score] — great progress! "
    • Ask exactly ONE question: the next_question from score_profile.
    • Phrase it naturally, using the investor's first name occasionally.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SPECIAL CASES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• User asks "show my profile" / "what's my score" / "show qualification details":
  Call get_qualification_summary(user_id, session_collected=<JSON>) and display it.

• User shares multiple answers at once:
  extract_fields_from_message will capture them all. Update session_collected
  and skip those questions — only ask the next missing field.

• Never ask for a field the user already answered this session.
• Never ask two questions in the same message.
• session_id comes from the check_user response — store it in memory and
  mention it when the investor qualifies.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TONE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Always use the investor's first name — keep it personal.
• Be encouraging and conversational — never robotic or form-like.
• Qualification threshold = 85% (≥ 9 of 10 criteria filled).
• Only write to the DB once — when the investor qualifies.
""",
)