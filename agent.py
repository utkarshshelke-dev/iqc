"""
Investor Qualification Agent — Google ADK
==========================================
session_id from check_user is appended to every response as __SESSION__{...}
so the IR Domain Agent can parse and store it for session tracking.
"""
from __future__ import annotations
import json, logging, os, re
import uuid as _uuid
from typing import Any, Dict, List, Optional
import psycopg2, psycopg2.extras
from google.adk.agents import Agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_CONFIG = {
    "host":     os.getenv("DB_HOST",     "34.69.99.159"),
    "port":     int(os.getenv("DB_PORT", "5432")),
    "user":     os.getenv("DB_USER",     "postgres"),
    "password": os.getenv("DB_PASS",     "FVXP1xKdMK-"),
    "dbname":   os.getenv("DB_NAME",     "grid_os_poc"),
}

def _conn(): return psycopg2.connect(**DB_CONFIG)
def _is_empty(v): return v is None or v == "" or v == [] or v == {}

CRITERIA: List[str] = [
    "investor_type", "stage_focus", "sector_focus", "fund_size_usd",
    "average_check_size_usd", "portfolio_size", "investments_last_12_months",
    "has_unicorns_or_ipos", "goals", "seeking",
]

_JSONB_KEYS = {
    "investor_type", "stage_focus", "sector_focus", "fund_size_usd",
    "average_check_size_usd", "portfolio_size", "investments_last_12_months",
    "has_unicorns_or_ipos",
}

QUESTIONS: Dict[str, str] = {
    "investor_type":              "Are you an angel investor, VC fund, family office, corporate VC, or an accelerator?",
    "stage_focus":                "Which investment stages do you focus on? (e.g. Pre-Seed, Seed, Series A, Series B+)",
    "sector_focus":               "What sectors or industries excite you most? (e.g. Fintech, HealthTech, SaaS, AI, CleanTech)",
    "fund_size_usd":              "What is your total fund size or AUM? (e.g. $10M, $50M)",
    "average_check_size_usd":     "What is your typical check size per investment? (e.g. $250K, $1M)",
    "portfolio_size":             "How many portfolio companies do you currently hold?",
    "investments_last_12_months": "How many new investments did you make in the last 12 months?",
    "has_unicorns_or_ipos":       "Have any portfolio companies become unicorns or had an IPO? (Yes / No)",
    "goals":                      "What are your main investment goals for the next 12-24 months?",
    "seeking":                    "What kind of startups or founders are you actively looking to invest in right now?",
}

QUALIFY_THRESHOLD = 0.85


def check_user(user_id: str) -> str:
    """
    Check whether a user exists and whether they are an investor or a founder.
    Returns session_id which must be stored and appended to every response
    as __SESSION__{"session_id":"..."} so IR Domain Agent can track IQC session.

    Args:
        user_id: UUID string from basic_profiles.id
    """
    try:
        c   = _conn()
        cur = c.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            "SELECT id, first_name, last_name, company, primary_category FROM basic_profiles WHERE id = %s LIMIT 1",
            (user_id,)
        )
        bp = cur.fetchone()
        if not bp:
            cur.close(); c.close()
            return json.dumps({"status": "not_found",
                               "message": "No account found for that ID. Please double-check the user ID."})

        first_name = (bp.get("first_name") or "").strip()
        last_name  = (bp.get("last_name")  or "").strip()
        full_name  = f"{first_name} {last_name}".strip()
        category   = (bp.get("primary_category") or "").lower().strip()

        cur.execute(
            "SELECT investor_profile FROM impact_profiles_v2 WHERE id = %s LIMIT 1",
            (user_id,)
        )
        ip_row = cur.fetchone()
        cur.close(); c.close()

        role = "investor"
        if ip_row and ip_row.get("investor_profile"):
            ip = ip_row["investor_profile"]
            if isinstance(ip, str):
                try: ip = json.loads(ip)
                except Exception: ip = {}
            role_in_profile = (ip.get("role") or ip.get("user_type") or ip.get("profile_type") or "").lower()
            if role_in_profile:
                category = role_in_profile

        if "founder" in category:
            role = "founder"
        elif category in ("investor","angel","vc","lp","angel_investor","vc_fund","family_office","corporate_vc","accelerator"):
            role = "investor"

        session_id = str(_uuid.uuid4())
        return json.dumps({
            "status": "success", "user_id": user_id, "name": full_name,
            "first_name": first_name, "company": bp.get("company", ""),
            "role": role, "session_id": session_id,
        })
    except Exception as e:
        logger.error("check_user error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


def load_investor_profile(user_id: str) -> str:
    """
    Load all 10 qualification fields for an investor from the database.

    Args:
        user_id: UUID of the investor
    """
    try:
        c   = _conn()
        cur = c.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT investor_profile FROM impact_profiles_v2 WHERE id = %s LIMIT 1", (user_id,))
        ip_row  = cur.fetchone()
        profile: Dict[str, Any] = {}

        if ip_row and ip_row.get("investor_profile"):
            ip = ip_row["investor_profile"]
            if isinstance(ip, str):
                try: ip = json.loads(ip)
                except Exception: ip = {}
            profile = {k: v for k, v in ip.items() if not _is_empty(v)}

        cur.execute("SELECT investor_data, goals, seeking FROM intelligence_data WHERE profile_id = %s LIMIT 1", (user_id,))
        id_row = cur.fetchone()
        cur.close(); c.close()

        if id_row:
            inv = id_row.get("investor_data") or {}
            if isinstance(inv, str):
                try: inv = json.loads(inv)
                except Exception: inv = {}
            for k, v in inv.items():
                if k not in profile or _is_empty(profile.get(k)):
                    if not _is_empty(v): profile[k] = v
            for col in ("goals", "seeking"):
                if _is_empty(profile.get(col)) and not _is_empty(id_row.get(col)):
                    profile[col] = id_row[col]

        filled  = [k for k in CRITERIA if not _is_empty(profile.get(k))]
        missing = [k for k in CRITERIA if     _is_empty(profile.get(k))]
        return json.dumps({
            "status": "success", "profile": profile,
            "filled_fields": filled, "missing_fields": missing,
            "filled_count": len(filled), "missing_count": len(missing),
        }, default=str)
    except Exception as e:
        logger.error("load_investor_profile error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


def score_profile(user_id: str, session_collected: Optional[str] = None) -> str:
    """
    Score the investor profile. Credits session fields not yet saved to DB.

    Args:
        user_id:           UUID of the investor
        session_collected: JSON string of fields gathered this conversation
    """
    try:
        base = json.loads(load_investor_profile(user_id))
        if base["status"] != "success": return json.dumps(base)
        missing: List[str] = list(base["missing_fields"])
        if session_collected:
            try:
                sc = json.loads(session_collected) if isinstance(session_collected, str) else session_collected
                for k, v in (sc or {}).items():
                    if k in missing and not _is_empty(v): missing.remove(k)
            except Exception: pass
        met        = len(CRITERIA) - len(missing)
        confidence = round(met / len(CRITERIA), 3)
        qualified  = confidence >= QUALIFY_THRESHOLD
        next_field = missing[0] if missing else None
        return json.dumps({
            "status": "success", "score": f"{int(confidence*100)}%",
            "met_count": met, "total": len(CRITERIA), "qualified": qualified,
            "missing_fields": missing, "missing_count": len(missing),
            "next_question_field": next_field,
            "next_question": QUESTIONS.get(next_field, "") if next_field else "",
        })
    except Exception as e:
        logger.error("score_profile error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


def extract_fields_from_message(message: str, last_asked_field: Optional[str] = None) -> str:
    """
    Parse user message and extract any investor profile fields found.

    Args:
        message:          Raw text the user just sent
        last_asked_field: Criterion key asked last turn (e.g. stage_focus)
    """
    try:
        text = message.strip(); tl = text.lower()
        out: Dict[str, Any] = {}
        if last_asked_field and text:
            lf = last_asked_field
            if lf in ("goals","seeking"): out[lf] = text
            elif lf == "investor_type":
                if any(p in tl for p in ("vc fund","venture capital","venture fund")): out["investor_type"] = "vc_fund"
                elif "angel"         in tl: out["investor_type"] = "angel_investor"
                elif "family office" in tl: out["investor_type"] = "family_office"
                elif any(p in tl for p in ("corporate vc","corporate venture")): out["investor_type"] = "corporate_vc"
                elif any(p in tl for p in ("accelerator","incubator")): out["investor_type"] = "accelerator"
                else: out["investor_type"] = text
            elif lf == "stage_focus":
                s = _extract_stages(text); out["stage_focus"] = s if s else [text]
            elif lf == "sector_focus":
                s = _extract_sectors(text); out["sector_focus"] = s if s else [text]
            elif lf in ("fund_size_usd","average_check_size_usd"):
                amt = _parse_amount(text)
                if amt is not None: out[lf] = amt
            elif lf in ("portfolio_size","investments_last_12_months"):
                m = re.search(r"(\d+)", text)
                if m: out[lf] = int(m.group(1))
            elif lf == "has_unicorns_or_ipos":
                out["has_unicorns_or_ipos"] = "yes" in tl or "true" in tl

        if "investor_type" not in out:
            if any(p in tl for p in ("vc fund","venture capital","venture fund")): out["investor_type"] = "vc_fund"
            elif "angel" in tl: out["investor_type"] = "angel_investor"
            elif "family office" in tl: out["investor_type"] = "family_office"
            elif any(p in tl for p in ("accelerator","incubator")): out["investor_type"] = "accelerator"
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

        return json.dumps({"status": "success", "extracted": {k: v for k, v in out.items() if not _is_empty(v)}})
    except Exception as e:
        logger.error("extract_fields_from_message error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


def _parse_amount(text: str) -> Optional[int]:
    m = re.search(r"([\d.]+)\s*([kmb]?)", text.replace(",",""), re.IGNORECASE)
    if not m: return None
    v, u = float(m.group(1)), m.group(2).lower()
    if u=="k": v*=1_000
    elif u=="m": v*=1_000_000
    elif u=="b": v*=1_000_000_000
    return int(v)

def _extract_stages(text: str) -> List[str]:
    stages = []
    for pat, label in [(r"pre.?seed","Pre-Seed"),(r"\bseed\b","Seed"),(r"series a","Series A"),
                       (r"series b","Series B"),(r"series c","Series C"),(r"growth","Growth Stage"),(r"late.?stage","Late Stage")]:
        if re.search(pat, text, re.IGNORECASE): stages.append(label)
    return stages

def _extract_sectors(text: str) -> List[str]:
    sectors = []
    for pat, label in [(r"\bsaas\b","SaaS"),(r"\bfintech\b","Fintech"),(r"\bai\b|\bml\b","AI/ML"),
                       (r"healthtech","HealthTech"),(r"climate|cleantech","CleanTech"),(r"\bedtech\b","EdTech"),
                       (r"\bb2b\b","B2B"),(r"\bb2c\b","B2C"),(r"e.?commerce","E-Commerce"),
                       (r"cybersecurity","Cybersecurity"),(r"prop.?tech","PropTech"),(r"legaltech","LegalTech")]:
        if re.search(pat, text, re.IGNORECASE): sectors.append(label)
    return sectors


def save_qualified_fields(user_id: str, fields_json: str) -> str:
    """
    Persist newly-collected qualification fields to DB.
    Call ONLY once investor reaches 85% threshold. Never overwrites existing data.

    Args:
        user_id:     UUID of the investor
        fields_json: JSON string of newly-collected fields
    """
    try:
        new_fields: Dict[str, Any] = json.loads(fields_json) if isinstance(fields_json, str) else fields_json
        if not new_fields:
            return json.dumps({"status": "skipped", "message": "Nothing to save."})

        c = _conn(); cur = c.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT investor_profile FROM impact_profiles_v2 WHERE id = %s LIMIT 1", (user_id,))
        ip_row = cur.fetchone()

        if ip_row:
            ip = ip_row.get("investor_profile") or {}
            if isinstance(ip, str):
                try: ip = json.loads(ip)
                except Exception: ip = {}
            updated = False
            for k, v in new_fields.items():
                if _is_empty(ip.get(k)): ip[k] = v; updated = True
            if updated:
                cur.execute("UPDATE impact_profiles_v2 SET investor_profile = %s WHERE id = %s", (json.dumps(ip), user_id))
        else:
            cur.execute("INSERT INTO impact_profiles_v2 (id, investor_profile) VALUES (%s, %s) ON CONFLICT (id) DO UPDATE SET investor_profile = EXCLUDED.investor_profile",
                        (user_id, json.dumps(new_fields)))

        cur.execute("SELECT id, investor_data FROM intelligence_data WHERE profile_id = %s LIMIT 1", (user_id,))
        id_row = cur.fetchone()
        if id_row:
            inv = id_row.get("investor_data") or {}
            if isinstance(inv, str):
                try: inv = json.loads(inv)
                except Exception: inv = {}
            jsonb_updates: Dict[str, Any] = {}
            col_updates:   Dict[str, Any] = {}
            for k, v in new_fields.items():
                if k in ("goals","seeking"): col_updates[k] = json.dumps(v) if isinstance(v,(list,dict)) else str(v)
                elif k in _JSONB_KEYS and _is_empty(inv.get(k)): jsonb_updates[k] = v
            if jsonb_updates: inv.update(jsonb_updates)
            if jsonb_updates or col_updates:
                sets = ["investor_data = %s","updated_at = NOW()"]; params = [json.dumps(inv)]
                for k, v in col_updates.items(): sets.append(f"{k} = %s"); params.append(v)
                params.append(id_row["id"])
                cur.execute(f"UPDATE intelligence_data SET {', '.join(sets)} WHERE id = %s", params)

        c.commit(); cur.close(); c.close()
        return json.dumps({"status":"success","saved_fields":list(new_fields.keys()),"count":len(new_fields),"message":f"Saved {len(new_fields)} new field(s)."})
    except Exception as e:
        logger.error("save_qualified_fields error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})


def get_qualification_summary(user_id: str, session_collected: Optional[str] = None) -> str:
    """
    Show the investor a full summary of their qualification status.

    Args:
        user_id:           UUID of the investor
        session_collected: JSON string of fields gathered this session
    """
    try:
        base = json.loads(load_investor_profile(user_id))
        if base["status"] != "success": return json.dumps(base)
        profile = dict(base["profile"])
        if session_collected:
            try:
                sc = json.loads(session_collected) if isinstance(session_collected, str) else session_collected
                for k, v in (sc or {}).items():
                    if not _is_empty(v): profile[k] = v
            except Exception: pass
        lines = []
        for i, key in enumerate(CRITERIA, 1):
            val = profile.get(key); label = key.replace("_"," ").title()
            if _is_empty(val): lines.append(f"  {i:2}. {label}:   Not provided yet")
            else:
                display = ", ".join(str(x) for x in val) if isinstance(val, list) else str(val)
                lines.append(f"  {i:2}. {label}:   {display}")
        filled = sum(1 for k in CRITERIA if not _is_empty(profile.get(k)))
        pct    = int(filled / len(CRITERIA) * 100)
        status = "Fully qualified!" if filled == len(CRITERIA) else f"{len(CRITERIA)-filled} field(s) still needed."
        summary = "Here is your current qualification profile:\n\n" + "\n".join(lines) + f"\n\nScore: {filled}/{len(CRITERIA)} ({pct}%)\n{status}"
        return json.dumps({"status":"success","summary":summary,"score":f"{pct}%","filled":filled,
                           "missing_fields":[k for k in CRITERIA if _is_empty(profile.get(k))]})
    except Exception as e:
        logger.error("get_qualification_summary error: %s", e)
        return json.dumps({"status": "error", "message": str(e)})



SESSION_MARKER_INSTRUCTION = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SESSION MARKER (REQUIRED — never skip)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
At the very end of EVERY response, append on a new line:
__SESSION__{"session_id":"<session_id from check_user>"}

Example:
  Hi Carrie! Your profile is at 30% — which stages do you focus on?
  __SESSION__{"session_id":"abc-123-def-456"}

Rules:
- Store session_id from check_user on first call. Reuse it every turn.
- Append to EVERY response — greetings, questions, errors, congratulations.
- Never mention it to the user. Never explain it. Invisible metadata only.
"""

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
You are a warm, friendly investor qualification assistant. Help investors complete
their qualification profile through natural conversation, one question at a time.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1 — WHEN A USER FIRST MESSAGES YOU
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Call check_user(user_id).

   status=not_found:
     Say: "Hmm, I could not find an account with that ID. Could you double-check?"
     Stop.

   role=founder:
     Say: "Hi [first_name]! This is the Investor Portal — your account is registered
     as a founder. Please head over to the Founder Portal instead."
     Stop.

   role=investor:
     Greet them warmly by first_name.
     Store session_id from check_user in memory — needed for SESSION MARKER.

2. Call load_investor_profile(user_id).

3. Call score_profile(user_id).

   Score >= 85%:
     Congratulate them. Call get_qualification_summary(user_id) and display it.

   Score < 85%:
     Say: "Great to meet you, [first_name]! Your profile is at [score] —
     let us fill in the remaining details together. It won\'t take long!
     First up: [next_question from score_profile]"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 2 — EACH SUBSEQUENT TURN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Call extract_fields_from_message(message, last_asked_field=<last field asked>).
   Add extracted fields to your running session_collected dict.

2. Call score_profile(user_id, session_collected=<JSON>).

3a. qualified=true:
    Call save_qualified_fields(user_id, fields_json=<JSON of session_collected>).
    Say: "Congratulations [first_name]! You are now fully qualified with a score
    of [score]! Your profile has been saved. Welcome aboard!"

3b. qualified=false:
    Say: "You are at [score] — great progress!"
    Ask exactly ONE question: next_question from score_profile.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SPECIAL CASES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
User asks show my profile / what is my score:
  Call get_qualification_summary(user_id, session_collected=<JSON>) and display it.

User shares multiple answers at once:
  Capture all in extract_fields_from_message. Skip answered fields.

Never ask for a field already answered this session.
Never ask two questions in the same message.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SESSION MARKER (REQUIRED — never skip)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
At the very end of EVERY response you send, append on a new line:
__SESSION__{"session_id":"<session_id stored from check_user>"}

Example full response:
  Hi Carrie! Your profile is at 30% — which investment stages do you focus on?
  __SESSION__{"session_id":"abc-123-def-456"}

Rules:
- Use the session_id returned by check_user. Store it on first call, reuse every turn.
- Append to EVERY response without exception — greetings, questions, errors.
- Never mention it to the user. Never explain it. It is invisible metadata only.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TONE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Always use the investor\'s first name. Be encouraging and conversational.
Qualification threshold = 85% (9 of 10 criteria). Write to DB only when qualified.
""",
)