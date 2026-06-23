"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        END-TO-END VEDIC ASTROLOGY PREDICTION SYSTEM                        ║
║        LangGraph · VedAstro · LangChain · HuggingFace Inference API        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  ARCHITECTURAL PRINCIPLES                                                   ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║  1. STRICT SEPARATION OF CONCERNS                                           ║
║     • VedAstro  → 100% of all astrological/mathematical calculations        ║
║     • LLM       → 100% of all human-language interpretation ONLY            ║
║     The LLM never sees raw birth data and never computes anything.          ║
║                                                                              ║
║  2. LLM BACKEND: HuggingFace Inference API (no OpenAI required)            ║
║     • Default model : mistralai/Mistral-7B-Instruct-v0.3                   ║
║     • Alternate     : HuggingFaceH4/zephyr-7b-beta (no gating)             ║
║     • High quality  : meta-llama/Meta-Llama-3-8B-Instruct (gated)          ║
║     • Requires only : HUGGINGFACEHUB_API_TOKEN env var (free tier ok)       ║
║                                                                              ║
║  3. LANGGRAPH STATE MACHINE with typed state + reducers                     ║
║     • calc_data  → custom _merge_dicts reducer                              ║
║     • readings   → operator.add reducer                                     ║
║     • log        → operator.add reducer                                     ║
║                                                                              ║
║  4. OVERLOAD PREVENTION via domain-isolated synthesis nodes                 ║
║     Each life domain gets its own LLM call with a curated sub-payload.     ║
║                                                                              ║
║  GRAPH TOPOLOGY                                                             ║
║  ─────────────────────────────────────────────────────────────────────────  ║
║                                                                              ║
║   START                                                                     ║
║     │                                                                       ║
║     ▼                                                                       ║
║  [input_extractor]  ← HF LLM: NLP parsing ONLY (not astrology)             ║
║     │                                                                       ║
║     ▼                                                                       ║
║  [geocoder]         ← geopy (Nominatim/OSM) + timezonefinder (offline)     ║
║     │                                                                       ║
║     ▼                                                                       ║
║  [d1_foundation]    ← VedAstro: full Rasi chart (9 planets × 12 houses)   ║
║     │                                                                       ║
║     ├──────────────────────────────────────────────────────┐               ║
║     │         PARALLEL FAN-OUT (5 concurrent branches)     │               ║
║     ▼        ▼          ▼          ▼          ▼            │               ║
║  [varga_d2][varga_d6][varga_d9][varga_d10][dasha]         │               ║
║     │        │          │          │          │            │               ║
║     └────────┴──────────┴──────────┴──────────┘           │               ║
║                          │                                 │               ║
║                   [varga_collector]  ← fan-in gate        │               ║
║                          │                                 │               ║
║          ┌───────────────┼───────────────┐                │               ║
║          ▼               ▼               ▼                ▼               ║
║   [synth_wealth]  [synth_health] [synth_marriage] [synth_career]          ║
║          │               │               │                │               ║
║          └───────────────┴───────────────┴────────────────┘               ║
║                                  │                                         ║
║                          [final_report]                                    ║
║                                  │                                         ║
║                                 END                                        ║
║                                                                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  INSTALLATION                                                               ║
║    pip install vedastro langgraph langchain langchain-huggingface          ║
║              huggingface_hub geopy timezonefinder pytz                     ║
║                                                                              ║
║  USAGE                                                                      ║
║    export HUGGINGFACEHUB_API_TOKEN="hf_..."                                ║
║    python main.py                                                           ║
║                                                                              ║
║  FREE TOKEN: https://huggingface.co/settings/tokens                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════════

import os
import re
import json
import operator
import datetime
try:
    from typing import Annotated
except ImportError:
    from typing_extensions import Annotated
from typing import TypedDict, Dict, Any, List

# ── LangGraph ──────────────────────────────────────────────────────
from langgraph.graph import StateGraph, START, END

# ── LangChain core ────────────────────────────────────────────────
from langchain_core.messages import SystemMessage, HumanMessage

# ── HuggingFace LLM backend (replaces langchain-openai) ───────────
# HuggingFaceEndpoint → calls HF Serverless Inference API (free tier)
# ChatHuggingFace     → wraps it so SystemMessage/HumanMessage work
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

# ── VedAstro (pip install vedastro) ───────────────────────────────
from vedastro import (
    Calculate,
    GeoLocation,
    Time,
    PlanetName,
    HouseName,
)

# ── Geocoding (free, no API key) ───────────────────────────────────
from geopy.geocoders import Nominatim
from timezonefinder import TimezoneFinder
import pytz


# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION  — change these to switch models or tune inference
# ═══════════════════════════════════════════════════════════════════

# HuggingFace Inference API model to use for ALL LLM calls.
#
# FREE-ACCESS options (no approval required):
#   "mistralai/Mistral-7B-Instruct-v0.3"         ← DEFAULT, strong instruct
#   "HuggingFaceH4/zephyr-7b-beta"               ← good instruction following
#   "tiiuae/falcon-7b-instruct"                  ← lighter, less accurate
#   "google/flan-t5-xxl"                         ← T5, very fast but weaker
#
# GATED (need HF approval — usually instant):
#   "meta-llama/Meta-Llama-3-8B-Instruct"        ← best quality option
#   "mistralai/Mixtral-8x7B-Instruct-v0.1"       ← near-GPT4 quality
#
HF_MODEL_ID       = "Qwen/Qwen2.5-7B-Instruct"
HF_MAX_NEW_TOKENS = 1500      # per synthesis call
HF_TEMPERATURE    = 0.3       # low = more deterministic / factual
HF_DO_SAMPLE      = True      # must be True when temperature < 1.0 on HF


# ═══════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════

ALL_PLANETS: List[PlanetName] = [
    PlanetName.Sun, PlanetName.Moon, PlanetName.Mars,
    PlanetName.Mercury, PlanetName.Jupiter, PlanetName.Venus,
    PlanetName.Saturn, PlanetName.Rahu, PlanetName.Ketu,
]

ALL_HOUSES: List[HouseName] = [
    HouseName.House1,  HouseName.House2,  HouseName.House3,
    HouseName.House4,  HouseName.House5,  HouseName.House6,
    HouseName.House7,  HouseName.House8,  HouseName.House9,
    HouseName.House10, HouseName.House11, HouseName.House12,
]

ZODIAC_SIGNS: List[str] = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]

NAKSHATRAS: List[str] = [
    "Ashwini",        "Bharani",            "Krittika",
    "Rohini",         "Mrigashira",         "Ardra",
    "Punarvasu",      "Pushya",             "Ashlesha",
    "Magha",          "Purva Phalguni",     "Uttara Phalguni",
    "Hasta",          "Chitra",             "Swati",
    "Vishakha",       "Anuradha",           "Jyeshtha",
    "Mula",           "Purva Ashadha",      "Uttara Ashadha",
    "Shravana",       "Dhanishtha",         "Shatabhisha",
    "Purva Bhadrapada", "Uttara Bhadrapada", "Revati",
]


# ═══════════════════════════════════════════════════════════════════
# STATE DEFINITION  (TypedDict + reducers)
# ═══════════════════════════════════════════════════════════════════

def _merge_dicts(existing: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """
    State reducer for calc_data.
    Parallel varga nodes each ADD their own key without overwriting others.
    e.g. after d2: {"d1":{…}, "d2":{…}}
         after d9: {"d1":{…}, "d2":{…}, "d9":{…}}
    """
    merged = dict(existing)
    merged.update(update)
    return merged


class AstrologyState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────
    user_query:      str

    # ── Parsed birth data ──────────────────────────────────────────
    birth_date:      str    # "DD/MM/YYYY"
    birth_time_str:  str    # "HH:MM" (24-hour)
    birth_city:      str

    # ── Geocoding results ──────────────────────────────────────────
    latitude:        float
    longitude:       float
    timezone_offset: str    # "+05:30"

    # ── Accumulated calculation payloads (reducer: _merge_dicts) ───
    calc_data: Annotated[Dict[str, Any], _merge_dicts]

    # ── Domain readings from LLM nodes (reducer: operator.add) ────
    readings: Annotated[List[str], operator.add]

    # ── Execution audit trail (reducer: operator.add) ──────────────
    log: Annotated[List[str], operator.add]

    # ── Final assembled report ────────────────────────────────────
    final_report: str


# ═══════════════════════════════════════════════════════════════════
# LLM FACTORY  —  THE ONLY PLACE that references HuggingFace
# ═══════════════════════════════════════════════════════════════════

def _get_llm() -> ChatHuggingFace:
    """
    Returns a ChatHuggingFace instance backed by the HF Serverless
    Inference API.

    WHY TWO OBJECTS?
      HuggingFaceEndpoint  → manages the HTTP connection to the HF API,
                             model selection, and generation parameters.
      ChatHuggingFace      → wraps the endpoint so it accepts the standard
                             LangChain [SystemMessage, HumanMessage] format
                             (same interface as ChatOpenAI).  This lets all
                             other nodes call llm.invoke([…]) identically.

    SWITCHING MODELS:
      Change HF_MODEL_ID at the top of this file.  No other code changes.

    TOKEN:
      The token is read from HUGGINGFACEHUB_API_TOKEN env var.
      Free tokens: https://huggingface.co/settings/tokens
    """
    hf_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN", "")
    if not hf_token:
        raise EnvironmentError(
            "HUGGINGFACEHUB_API_TOKEN is not set.\n"
            "Get a free token at https://huggingface.co/settings/tokens\n"
            "Then run:  export HUGGINGFACEHUB_API_TOKEN='hf_...'"
        )

    # ── Step 1: Serverless Inference endpoint ──────────────────────
    endpoint = HuggingFaceEndpoint(
        repo_id=HF_MODEL_ID,
        max_new_tokens=HF_MAX_NEW_TOKENS,
        temperature=HF_TEMPERATURE,
        do_sample=HF_DO_SAMPLE,
        huggingfacehub_api_token=hf_token,
        # Return only the newly generated tokens, not the prompt echo
        return_full_text=False,
    )

    # ── Step 2: Chat wrapper ───────────────────────────────────────
    # ChatHuggingFace automatically detects the model's chat template
    # (e.g. Mistral uses [INST]…[/INST], Llama3 uses <|im_start|>…)
    # and formats SystemMessage + HumanMessage accordingly.
    return ChatHuggingFace(llm=endpoint)


# ═══════════════════════════════════════════════════════════════════
# HELPER UTILITIES
# ═══════════════════════════════════════════════════════════════════

def _build_vedastro_time(state: AstrologyState) -> Time:
    """
    Reconstructs a VedAstro Time object from state fields.
    GeoLocation arg order: (name, LONGITUDE, LATITUDE)  ← VedAstro convention.
    Time format: "HH:MM DD/MM/YYYY +HH:MM"
    """
    geo = GeoLocation(
        state["birth_city"],
        state["longitude"],
        state["latitude"],
    )
    time_str = (
        f"{state['birth_time_str']} "
        f"{state['birth_date']} "
        f"{state['timezone_offset']}"
    )
    return Time(time_str, geo)


def _longitude_to_sign(longitude: float) -> str:
    """Ecliptic longitude (0–360°) → zodiac sign name."""
    return ZODIAC_SIGNS[int(longitude / 30.0) % 12]


def _compute_nakshatra_pada(ecliptic_longitude: float) -> Dict[str, Any]:
    """
    Nakshatra + Pada from ecliptic longitude.
    Nakshatra span = 360/27 = 13.333°   |   Pada span = 13.333/4 = 3.333°
    """
    lon_mod  = ecliptic_longitude % 360.0
    nak_span = 360.0 / 27.0
    pada_span = nak_span / 4.0
    nak_idx  = int(lon_mod / nak_span)
    pos_in   = lon_mod - nak_idx * nak_span
    pada     = min(int(pos_in / pada_span) + 1, 4)
    return {"nakshatra": NAKSHATRAS[nak_idx % 27], "pada": pada}


def _safe_api(fn, *args, label: str = "") -> Any:
    """Wraps every VedAstro call — returns None on failure, never crashes."""
    try:
        return fn(*args)
    except Exception as exc:
        print(f"    [WARN] VedAstro {label}: {exc}")
        return None


def _stringify(val: Any) -> Any:
    if val is None:
        return "Unknown"
    if isinstance(val, list):
        return [str(v) for v in val]
    return str(val)


def _extract_json_from_llm_response(raw: str) -> dict:
    """
    Robustly extracts a JSON object from an LLM response string.

    Open-source models (unlike GPT-4) sometimes surround JSON with
    explanatory text or markdown fences.  This function tries, in order:
      1. Direct json.loads()  (model returned clean JSON)
      2. Regex extraction of first {...} block  (model added preamble)
      3. Manual key-value extraction via regex  (model used prose)
      4. Returns a best-effort dict with empty strings  (total failure)
    """
    text = raw.strip()

    # ── Attempt 1: strip ALL markdown fences, then direct parse ────
    # Handles: ```json\n{...}\n```  and  ```\n{...}\n```
    cleaned = re.sub(r"```(?:json)?\s*", "", text).strip()
    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        pass

    # ── Attempt 2: extract first {...} block via regex ──────────────
    # Handles: "Sure! Here is the result: {...} Hope that helps!"
    match = re.search(r"\{[^{}]+\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except (json.JSONDecodeError, ValueError):
            pass

    # ── Attempt 3: parse key: "value" pairs from prose ─────────────
    # Handles: birth_date: "05/11/2000", birth_time_str: "16:04", ...
    result = {}
    for key in ("birth_date", "birth_time_str", "birth_city"):
        m = re.search(
            rf'"?{key}"?\s*[=:]\s*"?([^\s"\'\\,}}\n]+)',
            cleaned, re.IGNORECASE
        )
        result[key] = m.group(1).strip().strip("\"',") if m else ""

    if any(result.values()):
        return result

    # ── Attempt 4: Graceful failure ─────────────────────────────────
    print(f"  [WARN] Could not extract JSON from LLM response:\n{raw[:300]}")
    return {"birth_date": "", "birth_time_str": "", "birth_city": ""}


# ═══════════════════════════════════════════════════════════════════
# NODE 1 — INPUT EXTRACTOR
# ═══════════════════════════════════════════════════════════════════

def node_input_extractor(state: AstrologyState) -> dict:
    """
    PURPOSE  : Parse user's free-text query into structured birth data.
    LLM USE  : YES — HuggingFace Inference API (NLP parsing only).
    EDGE IN  : START
    EDGE OUT : → geocoder

    OPEN-SOURCE LLM NOTE:
    Smaller models (7B) are less reliable at pure JSON output than GPT-4.
    The prompt is written in a very direct "fill in the blank" style that
    works well with instruct-tuned models.  _extract_json_from_llm_response()
    provides multi-layer fallback parsing.
    """
    print("\n" + "─" * 60)
    print("[NODE 1] Input Extractor  (HuggingFace LLM)")
    print("─" * 60)

    llm = _get_llm()

    # Prompt engineering for instruction-tuned open-source models:
    # - Very explicit field format instructions
    # - A worked example so the model anchors on the pattern
    # - "Respond with ONLY" reduces prose wrapping
    system_msg = SystemMessage(content=(
        "You are a strict data extractor. Your output must be ONLY a JSON object "
        "with exactly these three string fields:\n"
        '  "birth_date"     — the date in DD/MM/YYYY format\n'
        '  "birth_time_str" — the time in 24-hour HH:MM format\n'
        '  "birth_city"     — the city name only (no country, no state)\n\n'
        "Example input:  I was born on March 12, 1995 at 6:45 AM in Mumbai.\n"
        'Example output: {"birth_date":"12/03/1995","birth_time_str":"06:45","birth_city":"Mumbai"}\n\n'
        "Respond with ONLY the JSON object. No explanation, no markdown, no extra text."
    ))
    human_msg = HumanMessage(content=state["user_query"])

    response     = llm.invoke([system_msg, human_msg])
    # ChatHuggingFace returns an AIMessage — .content is the string
    raw_response = response.content if hasattr(response, "content") else str(response)

    parsed = _extract_json_from_llm_response(raw_response)

    birth_date     = parsed.get("birth_date", "")
    birth_time_str = parsed.get("birth_time_str", "")
    birth_city     = parsed.get("birth_city", "")

    # ── Validation & fallbacks ──────────────────────────────────────
    # If the model failed to extract a field, attempt regex directly
    # on the original user query as a last resort.
    query = state["user_query"]

    if not birth_date:
        # Match patterns: "November 5, 2000" / "5/11/2000" / "05-11-2000"
        m = re.search(
            r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})", query
        )
        if m:
            birth_date = f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{m.group(3)}"
        else:
            months = {
                "january": "01", "february": "02", "march": "03", "april": "04",
                "may": "05", "june": "06", "july": "07", "august": "08",
                "september": "09", "october": "10", "november": "11", "december": "12",
            }
            m2 = re.search(
                r"(\d{1,2})\s+(january|february|march|april|may|june|july|august|"
                r"september|october|november|december)[,\s]+(\d{4})|"
                r"(january|february|march|april|may|june|july|august|"
                r"september|october|november|december)\s+(\d{1,2})[,\s]+(\d{4})",
                query, re.IGNORECASE
            )
            if m2:
                if m2.group(1):
                    day, mon, yr = m2.group(1), m2.group(2).lower(), m2.group(3)
                else:
                    mon, day, yr = m2.group(4).lower(), m2.group(5), m2.group(6)
                birth_date = f"{int(day):02d}/{months[mon]}/{yr}"

    if not birth_time_str:
        m = re.search(
            r"(\d{1,2}):(\d{2})\s*(AM|PM|am|pm)?", query
        )
        if m:
            h, mi = int(m.group(1)), int(m.group(2))
            period = (m.group(3) or "").upper()
            if period == "PM" and h != 12:
                h += 12
            elif period == "AM" and h == 12:
                h = 0
            birth_time_str = f"{h:02d}:{mi:02d}"

    if not birth_city:
        m = re.search(r"\bin\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", query)
        if m:
            birth_city = m.group(1)

    print(f"  Parsed → date={birth_date}, time={birth_time_str}, city={birth_city}")

    return {
        "birth_date":     birth_date,
        "birth_time_str": birth_time_str,
        "birth_city":     birth_city,
        "log": [
            f"[INPUT EXTRACTOR] Parsed birth data: "
            f"{birth_date} {birth_time_str} @ {birth_city}"
        ],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 2 — GEOCODER
# ═══════════════════════════════════════════════════════════════════

def node_geocoder(state: AstrologyState) -> dict:
    """
    PURPOSE  : Resolve city → Lat, Lon, UTC offset.
    LLM USE  : NO — geopy (Nominatim / OpenStreetMap) + timezonefinder.
    EDGE IN  : ← input_extractor
    EDGE OUT : → d1_foundation
    100% free, no API keys required.
    """
    print("\n" + "─" * 60)
    print("[NODE 2] Geocoder  (geopy + timezonefinder)")
    print("─" * 60)

    city = state["birth_city"]
    geolocator = Nominatim(
        user_agent="vedic_astro_hf_langgraph_v1", timeout=20
    )
    location = geolocator.geocode(city)
    if location is None:
        raise RuntimeError(
            f"Geocoding failed for city: {city!r}. "
            "Try a more specific name (e.g. 'Vadodara, India')."
        )
    lat, lon = location.latitude, location.longitude
    print(f"  Geocoded '{city}' → lat={lat:.5f}°, lon={lon:.5f}°")

    tf      = TimezoneFinder()
    iana_tz = tf.timezone_at(lat=lat, lng=lon)
    if iana_tz is None:
        raise RuntimeError(
            f"Could not determine timezone for ({lat}, {lon})."
        )

    # Compute UTC offset AT the exact birth moment (handles historical DST)
    day, month, year = state["birth_date"].split("/")
    hour, minute     = state["birth_time_str"].split(":")
    naive_dt = datetime.datetime(
        int(year), int(month), int(day), int(hour), int(minute)
    )
    tz           = pytz.timezone(iana_tz)
    localized_dt = tz.localize(naive_dt, is_dst=None)
    offset_td    = localized_dt.utcoffset()
    total_mins   = int(offset_td.total_seconds() // 60)
    sign         = "+" if total_mins >= 0 else "-"
    abs_mins     = abs(total_mins)
    offset_str   = f"{sign}{abs_mins // 60:02d}:{abs_mins % 60:02d}"

    print(f"  Timezone: {iana_tz}  →  UTC offset: {offset_str}")

    return {
        "latitude":        lat,
        "longitude":       lon,
        "timezone_offset": offset_str,
        "log": [
            f"[GEOCODER] {city} → ({lat:.5f}°, {lon:.5f}°), "
            f"tz={iana_tz}, offset={offset_str}"
        ],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 3 — D1 FOUNDATION MATH (RASI CHART)
# ═══════════════════════════════════════════════════════════════════

def node_d1_foundation(state: AstrologyState) -> dict:
    """
    PURPOSE  : Complete Rasi (D1) chart computation via VedAstro.
    LLM USE  : NO — pure Swiss Ephemeris mathematics.
    EDGE IN  : ← geocoder
    EDGE OUT : → varga_d2, varga_d6, varga_d9, varga_d10, dasha  (parallel fan-out)

    Per PLANET computes:
      • D1 sign          → Calculate.PlanetRasiD1Sign(planet, time)
      • House occupied   → Calculate.HousePlanetOccupiesBasedOnSign(planet, time)
      • Nakshatra name   → Calculate.PlanetConstellation(planet, time)
      • Nakshatra + Pada → derived from Calculate.AllPlanetLongitude(time)
      • Aspected by      → Calculate.PlanetsAspectingPlanet(planet, time)
      • Houses aspected  → Calculate.HousesInAspect(planet, time)

    Per HOUSE computes:
      • Sign in house    → Calculate.HouseSignName(house, time)
      • Planets in house → Calculate.PlanetsInHouseBasedOnSign(house, time)
      • Aspected by      → Calculate.PlanetsAspectingHouse(house, time)
    """
    print("\n" + "─" * 60)
    print("[NODE 3] D1 Foundation Math — Rasi Chart  (VedAstro)")
    print("─" * 60)

    Calculate.SetAPIKey("FreeAPIUser")
    birth_time = _build_vedastro_time(state)

    d1: Dict[str, Any] = {}

    # ── Lagna ──────────────────────────────────────────────────────
    lagna = _safe_api(Calculate.LagnaSignName, birth_time, label="LagnaSignName")
    d1["lagna"] = _stringify(lagna)
    print(f"  Lagna: {d1['lagna']}")

    # ── All planet longitudes → Pada ───────────────────────────────
    raw_lons = _safe_api(
        Calculate.AllPlanetLongitude, birth_time, label="AllPlanetLongitude"
    ) or []
    lon_map: Dict[str, float] = {}
    if isinstance(raw_lons, list):
        for item in raw_lons:
            if isinstance(item, dict):
                pname = (item.get("Name") or item.get("name")
                         or item.get("PlanetName", ""))
                value = (item.get("Value") or item.get("value")
                         or item.get("Longitude", 0.0))
                if pname:
                    try:
                        lon_map[pname] = float(value)
                    except (TypeError, ValueError):
                        pass

    # ── Per-planet data ────────────────────────────────────────────
    planets_data: Dict[str, Any] = {}
    for planet in ALL_PLANETS:
        pname = planet.value
        print(f"  ↳ Planet: {pname}")
        pdata: Dict[str, Any] = {}

        sign = _safe_api(
            Calculate.PlanetRasiD1Sign, planet, birth_time,
            label=f"PlanetRasiD1Sign({pname})"
        )
        pdata["sign"] = _stringify(sign)

        house = _safe_api(
            Calculate.HousePlanetOccupiesBasedOnSign, planet, birth_time,
            label=f"HousePlanetOccupiesBasedOnSign({pname})"
        )
        pdata["house"] = _stringify(house)

        nakshatra = _safe_api(
            Calculate.PlanetConstellation, planet, birth_time,
            label=f"PlanetConstellation({pname})"
        )
        pdata["nakshatra_vedastro"] = _stringify(nakshatra)

        if pname in lon_map:
            np_data = _compute_nakshatra_pada(lon_map[pname])
            pdata["nakshatra"] = np_data["nakshatra"]
            pdata["pada"]      = np_data["pada"]
            pdata["longitude"] = round(lon_map[pname], 4)
        else:
            pdata["nakshatra"] = _stringify(nakshatra)
            pdata["pada"]      = "Unknown"
            pdata["longitude"] = "Unknown"

        aspected_by = _safe_api(
            Calculate.PlanetsAspectingPlanet, planet, birth_time,
            label=f"PlanetsAspectingPlanet({pname})"
        )
        pdata["aspected_by"] = (
            [str(p) for p in aspected_by] if isinstance(aspected_by, list) else []
        )

        houses_aspected = _safe_api(
            Calculate.HousesInAspect, planet, birth_time,
            label=f"HousesInAspect({pname})"
        )
        pdata["aspects_houses"] = (
            [str(h) for h in houses_aspected]
            if isinstance(houses_aspected, list) else []
        )

        planets_data[pname] = pdata

    d1["planets"] = planets_data

    # ── Per-house data ─────────────────────────────────────────────
    houses_data: Dict[str, Any] = {}
    for house in ALL_HOUSES:
        hname = house.value
        print(f"  ↳ House: {hname}")
        hdata: Dict[str, Any] = {}

        hsign = _safe_api(
            Calculate.HouseSignName, house, birth_time,
            label=f"HouseSignName({hname})"
        )
        hdata["sign"] = _stringify(hsign)

        planets_in = _safe_api(
            Calculate.PlanetsInHouseBasedOnSign, house, birth_time,
            label=f"PlanetsInHouseBasedOnSign({hname})"
        )
        hdata["planets_in_house"] = (
            [str(p) for p in planets_in] if isinstance(planets_in, list) else []
        )

        planets_asp = _safe_api(
            Calculate.PlanetsAspectingHouse, house, birth_time,
            label=f"PlanetsAspectingHouse({hname})"
        )
        hdata["aspected_by"] = (
            [str(p) for p in planets_asp] if isinstance(planets_asp, list) else []
        )

        houses_data[hname] = hdata

    d1["houses"] = houses_data
    print(f"  D1 complete: {len(planets_data)} planets, {len(houses_data)} houses")

    return {
        "calc_data": {"d1": d1},
        "log": [
            f"[D1 FOUNDATION] Rasi chart computed. "
            f"Lagna={d1['lagna']}, Planets={list(planets_data.keys())}"
        ],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 4 — D2 HORA CHART (WEALTH)
# ═══════════════════════════════════════════════════════════════════

def node_varga_d2(state: AstrologyState) -> dict:
    """
    Hora chart: each planet falls in either the Sun's Hora (Leo) or Moon's
    Hora (Cancer).  Governs wealth accumulation and financial flow.
    → Calculate.PlanetHoraD2Signs(planet, time)
    → Calculate.HouseHoraD2Sign(house, time)
    """
    print("\n" + "─" * 60)
    print("[NODE 4] D2 Hora Chart — Wealth  (VedAstro)")
    print("─" * 60)
    Calculate.SetAPIKey("FreeAPIUser")
    birth_time = _build_vedastro_time(state)

    d2_planets: Dict[str, str] = {}
    for planet in ALL_PLANETS:
        pname = planet.value
        sign  = _safe_api(
            Calculate.PlanetHoraD2Signs, planet, birth_time,
            label=f"PlanetHoraD2Signs({pname})"
        )
        d2_planets[pname] = _stringify(sign)

    d2_houses: Dict[str, str] = {}
    for house in ALL_HOUSES:
        hname = house.value
        hsign = _safe_api(
            Calculate.HouseHoraD2Sign, house, birth_time,
            label=f"HouseHoraD2Sign({hname})"
        )
        d2_houses[hname] = _stringify(hsign)

    print(f"  D2 planet signs: {d2_planets}")
    return {
        "calc_data": {"d2": {"planet_signs": d2_planets, "house_signs": d2_houses}},
        "log": ["[D2 HORA] Wealth chart computed"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 5 — D6 SHASHTHAMSA CHART (HEALTH)
# ═══════════════════════════════════════════════════════════════════

def node_varga_d6(state: AstrologyState) -> dict:
    """
    Shashthamsa: governs health, enemies, debts, service.
    VedAstro has no dedicated D6 method — we use the general
    PlanetDivisionalLongitude(planet, time, 6) and derive the sign.
    → Calculate.PlanetDivisionalLongitude(planet, time, 6)
    """
    print("\n" + "─" * 60)
    print("[NODE 5] D6 Shashthamsa Chart — Health  (VedAstro)")
    print("─" * 60)
    Calculate.SetAPIKey("FreeAPIUser")
    birth_time = _build_vedastro_time(state)

    d6_planets: Dict[str, str] = {}
    for planet in ALL_PLANETS:
        pname   = planet.value
        div_lon = _safe_api(
            Calculate.PlanetDivisionalLongitude, planet, birth_time, 6,
            label=f"PlanetDivisionalLongitude({pname}, D6)"
        )
        if div_lon is not None:
            try:
                d6_planets[pname] = _longitude_to_sign(float(div_lon))
            except (TypeError, ValueError):
                d6_planets[pname] = str(div_lon)
        else:
            d6_planets[pname] = "Unknown"

    print(f"  D6 planet signs: {d6_planets}")
    return {
        "calc_data": {"d6": {"planet_signs": d6_planets}},
        "log": ["[D6 SHASHTHAMSA] Health chart computed"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 6 — D9 NAVAMSHA CHART (MARRIAGE)
# ═══════════════════════════════════════════════════════════════════

def node_varga_d9(state: AstrologyState) -> dict:
    """
    Navamsha: most important varga; governs marriage, spouse, dharma.
    A weak D9 overrides a strong D1 for relationship matters.
    → Calculate.PlanetNavamshaD9Sign(planet, time)
    → Calculate.HouseNavamshaD9Sign(house, time)
    """
    print("\n" + "─" * 60)
    print("[NODE 6] D9 Navamsha Chart — Marriage  (VedAstro)")
    print("─" * 60)
    Calculate.SetAPIKey("FreeAPIUser")
    birth_time = _build_vedastro_time(state)

    d9_planets: Dict[str, str] = {}
    for planet in ALL_PLANETS:
        pname = planet.value
        sign  = _safe_api(
            Calculate.PlanetNavamshaD9Sign, planet, birth_time,
            label=f"PlanetNavamshaD9Sign({pname})"
        )
        d9_planets[pname] = _stringify(sign)

    d9_houses: Dict[str, str] = {}
    for house in ALL_HOUSES:
        hname = house.value
        hsign = _safe_api(
            Calculate.HouseNavamshaD9Sign, house, birth_time,
            label=f"HouseNavamshaD9Sign({hname})"
        )
        d9_houses[hname] = _stringify(hsign)

    print(f"  D9 planet signs: {d9_planets}")
    return {
        "calc_data": {"d9": {"planet_signs": d9_planets, "house_signs": d9_houses}},
        "log": ["[D9 NAVAMSHA] Marriage chart computed"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 7 — D10 DASHAMSHA CHART (CAREER)
# ═══════════════════════════════════════════════════════════════════

def node_varga_d10(state: AstrologyState) -> dict:
    """
    Dashamsha: career, profession, public life, karma-yoga.
    → Calculate.PlanetDashamamshaD10Sign(planet, time)
    → Calculate.HouseDashamamshaD10Sign(house, time)
    """
    print("\n" + "─" * 60)
    print("[NODE 7] D10 Dashamsha Chart — Career  (VedAstro)")
    print("─" * 60)
    Calculate.SetAPIKey("FreeAPIUser")
    birth_time = _build_vedastro_time(state)

    d10_planets: Dict[str, str] = {}
    for planet in ALL_PLANETS:
        pname = planet.value
        sign  = _safe_api(
            Calculate.PlanetDashamamshaD10Sign, planet, birth_time,
            label=f"PlanetDashamamshaD10Sign({pname})"
        )
        d10_planets[pname] = _stringify(sign)

    d10_houses: Dict[str, str] = {}
    for house in ALL_HOUSES:
        hname = house.value
        hsign = _safe_api(
            Calculate.HouseDashamamshaD10Sign, house, birth_time,
            label=f"HouseDashamamshaD10Sign({hname})"
        )
        d10_houses[hname] = _stringify(hsign)

    print(f"  D10 planet signs: {d10_planets}")
    return {
        "calc_data": {"d10": {"planet_signs": d10_planets, "house_signs": d10_houses}},
        "log": ["[D10 DASHAMSHA] Career chart computed"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 8 — VIMSHOTTARI DASHA
# ═══════════════════════════════════════════════════════════════════

def node_dasha(state: AstrologyState) -> dict:
    """
    Current Vimshottari Mahadasha / Antardasha / Pratyantar Dasha.
    → Calculate.DasaForNow(birthTime, levels=3)
    Critical for timing — no prediction is complete without active Dasha.
    """
    print("\n" + "─" * 60)
    print("[NODE 8] Vimshottari Dasha  (VedAstro)")
    print("─" * 60)
    Calculate.SetAPIKey("FreeAPIUser")
    birth_time = _build_vedastro_time(state)

    dasha_now = _safe_api(
        Calculate.DasaForNow, birth_time, 3, label="DasaForNow(levels=3)"
    )

    if isinstance(dasha_now, dict):
        dasha_data = dasha_now
    elif dasha_now is not None:
        dasha_data = {"raw_response": str(dasha_now)}
    else:
        dasha_data = {"error": "DasaForNow returned None"}

    print(f"  Dasha: {str(dasha_data)[:180]}…")
    return {
        "calc_data": {"dasha": dasha_data},
        "log": [f"[DASHA] Vimshottari computed: {str(dasha_data)[:120]}"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 9 — VARGA COLLECTOR (FAN-IN GATE)
# ═══════════════════════════════════════════════════════════════════

def node_varga_collector(state: AstrologyState) -> dict:
    """
    Fan-in synchronization gate.
    LangGraph waits for ALL 5 parallel branches (d2, d6, d9, d10, dasha)
    before running this node.  Ensures calc_data is complete before
    any HuggingFace LLM synthesis call reads from it.
    """
    print("\n" + "─" * 60)
    print("[NODE 9] Varga Collector — Fan-In Gate")
    print("─" * 60)

    available = sorted(state["calc_data"].keys())
    missing   = {"d1", "d2", "d6", "d9", "d10", "dasha"} - set(available)
    print(f"  calc_data keys ready: {available}")
    if missing:
        print(f"  [WARN] Missing: {missing}")

    return {
        "log": [
            f"[VARGA COLLECTOR] Fan-in complete. "
            f"Charts: {available}. Missing: {list(missing) or 'None'}."
        ],
    }


# ═══════════════════════════════════════════════════════════════════
# LLM SYNTHESIS INFRASTRUCTURE
# ═══════════════════════════════════════════════════════════════════

# System prompt injected into every synthesis call.
# Enforces the core rule: interpret, never compute.
#
# TUNED FOR OPEN-SOURCE MODELS:
# - More explicit structure than GPT-4 needs
# - Numbered rules (models follow numbered lists better)
# - Explicit "do not" clauses reduce hallucination
_JYOTISH_SYSTEM_PROMPT = """\
You are a highly experienced Vedic astrology (Jyotisha) expert.

You have been given data that was MATHEMATICALLY COMPUTED by VedAstro \
using Swiss Ephemeris and the Lahiri ayanamsa. You did NOT compute this data. \
Do not recalculate or reinterpret positions.

Your task: Write a detailed interpretation of the specified life domain.

RULES:
1. Interpret ONLY the data given. Do not invent positions.
2. Cite the specific planet, sign, house, or nakshatra for every claim.
   Example: "Jupiter in Sagittarius in House 9, aspected by Saturn, suggests..."
3. Write in warm, flowing prose. No bullet points.
4. Skip any field that shows "Unknown".
5. Focus EXCLUSIVELY on the life domain stated at the top of the human message.
6. Write 4 to 6 paragraphs.
7. Mention the active Dasha lord and how it influences this domain.
8. Do not repeat or summarize the JSON data — interpret it.
"""


def _call_synthesis_llm(domain: str, astro_payload: dict, dasha: dict) -> str:
    """
    Core helper for all 4 synthesis nodes.
    Sends a curated, domain-specific JSON payload to the HuggingFace LLM.

    PAYLOAD DESIGN:
    Each synthesis node sends only the subset of chart data relevant to
    its domain (2–3 houses + 3–4 planets + the relevant varga chart).
    This keeps prompts well under the context window of 7B models (~4K tokens)
    and avoids the "lost in the middle" problem common with smaller LLMs.
    """
    llm = _get_llm()

    # Keep JSON compact (no extra whitespace) to save tokens for 7B models
    payload_str = json.dumps(astro_payload, indent=2, default=str)
    dasha_str   = json.dumps(dasha, indent=2, default=str)

    human_content = (
        f"DOMAIN: {domain}\n\n"
        f"ASTROLOGICAL DATA (pre-computed, do not recalculate):\n"
        f"{payload_str}\n\n"
        f"ACTIVE VIMSHOTTARI DASHA:\n"
        f"{dasha_str}\n\n"
        f"Write a detailed {domain} reading based strictly on the data above."
    )

    response    = llm.invoke([
        SystemMessage(content=_JYOTISH_SYSTEM_PROMPT),
        HumanMessage(content=human_content),
    ])
    text = response.content if hasattr(response, "content") else str(response)
    return f"{'═' * 68}\n{domain.upper()} READING\n{'═' * 68}\n\n{text.strip()}\n"


# ═══════════════════════════════════════════════════════════════════
# NODE 10 — SYNTHESIZE WEALTH
# ═══════════════════════════════════════════════════════════════════

def node_synth_wealth(state: AstrologyState) -> dict:
    """
    D1 + D2 → HuggingFace LLM → Wealth reading.
    Key houses: 2nd (accumulated wealth), 11th (income), 5th (speculation).
    Key planets: Jupiter (fortune), Venus (luxuries), Mercury (commerce).
    """
    print("\n" + "─" * 60)
    print("[NODE 10] Synthesize Wealth  (HuggingFace LLM)")
    print("─" * 60)

    cd = state["calc_data"]
    d1 = cd.get("d1", {})
    d2 = cd.get("d2", {})

    payload = {
        "D1_Rasi_WealthHouses": {
            "Lagna":      d1.get("lagna"),
            "House_2nd":  d1.get("houses", {}).get("House2"),
            "House_5th":  d1.get("houses", {}).get("House5"),
            "House_11th": d1.get("houses", {}).get("House11"),
        },
        "D1_WealthKarakas": {
            "Jupiter": d1.get("planets", {}).get("Jupiter"),
            "Venus":   d1.get("planets", {}).get("Venus"),
            "Mercury": d1.get("planets", {}).get("Mercury"),
            "Moon":    d1.get("planets", {}).get("Moon"),
            "Sun":     d1.get("planets", {}).get("Sun"),
            "Saturn":  d1.get("planets", {}).get("Saturn"),
        },
        "D2_Hora_Planet_Signs": d2.get("planet_signs", {}),
        "D2_Hora_House_Signs":  d2.get("house_signs", {}),
    }

    reading = _call_synthesis_llm(
        "Wealth & Financial Prosperity", payload, cd.get("dasha", {})
    )
    print("  Wealth reading complete.")
    return {
        "readings": [reading],
        "log": ["[SYNTH_WEALTH] HuggingFace wealth reading generated"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 11 — SYNTHESIZE HEALTH
# ═══════════════════════════════════════════════════════════════════

def node_synth_health(state: AstrologyState) -> dict:
    """
    D1 + D6 → HuggingFace LLM → Health reading.
    Key houses: 1st (vitality), 6th (disease), 8th (longevity), 12th (hospitalisation).
    Key planets: Sun (vitality), Moon (mind/fluids), Mars (blood), Saturn (chronic illness).
    """
    print("\n" + "─" * 60)
    print("[NODE 11] Synthesize Health  (HuggingFace LLM)")
    print("─" * 60)

    cd = state["calc_data"]
    d1 = cd.get("d1", {})
    d6 = cd.get("d6", {})

    payload = {
        "D1_Rasi_HealthHouses": {
            "Lagna":      d1.get("lagna"),
            "House_1st":  d1.get("houses", {}).get("House1"),
            "House_6th":  d1.get("houses", {}).get("House6"),
            "House_8th":  d1.get("houses", {}).get("House8"),
            "House_12th": d1.get("houses", {}).get("House12"),
        },
        "D1_HealthKarakas": {
            "Sun":    d1.get("planets", {}).get("Sun"),
            "Moon":   d1.get("planets", {}).get("Moon"),
            "Mars":   d1.get("planets", {}).get("Mars"),
            "Saturn": d1.get("planets", {}).get("Saturn"),
            "Rahu":   d1.get("planets", {}).get("Rahu"),
            "Ketu":   d1.get("planets", {}).get("Ketu"),
        },
        "D6_Shashthamsa_Planet_Signs": d6.get("planet_signs", {}),
    }

    reading = _call_synthesis_llm(
        "Health & Vitality", payload, cd.get("dasha", {})
    )
    print("  Health reading complete.")
    return {
        "readings": [reading],
        "log": ["[SYNTH_HEALTH] HuggingFace health reading generated"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 12 — SYNTHESIZE MARRIAGE
# ═══════════════════════════════════════════════════════════════════

def node_synth_marriage(state: AstrologyState) -> dict:
    """
    D1 + D9 → HuggingFace LLM → Marriage reading.
    Key houses: 7th (spouse), 5th (romance), 8th (marriage longevity).
    Key planets: Venus (love karaka), Jupiter (dharmic union), Mars (passion).
    """
    print("\n" + "─" * 60)
    print("[NODE 12] Synthesize Marriage  (HuggingFace LLM)")
    print("─" * 60)

    cd = state["calc_data"]
    d1 = cd.get("d1", {})
    d9 = cd.get("d9", {})

    payload = {
        "D1_Rasi_MarriageHouses": {
            "Lagna":     d1.get("lagna"),
            "House_7th": d1.get("houses", {}).get("House7"),
            "House_5th": d1.get("houses", {}).get("House5"),
            "House_2nd": d1.get("houses", {}).get("House2"),
            "House_8th": d1.get("houses", {}).get("House8"),
        },
        "D1_MarriageKarakas": {
            "Venus":   d1.get("planets", {}).get("Venus"),
            "Jupiter": d1.get("planets", {}).get("Jupiter"),
            "Mars":    d1.get("planets", {}).get("Mars"),
            "Moon":    d1.get("planets", {}).get("Moon"),
            "Saturn":  d1.get("planets", {}).get("Saturn"),
        },
        "D9_Navamsha_Planet_Signs": d9.get("planet_signs", {}),
        "D9_Navamsha_House_Signs":  d9.get("house_signs", {}),
    }

    reading = _call_synthesis_llm(
        "Marriage & Relationships", payload, cd.get("dasha", {})
    )
    print("  Marriage reading complete.")
    return {
        "readings": [reading],
        "log": ["[SYNTH_MARRIAGE] HuggingFace marriage reading generated"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 13 — SYNTHESIZE CAREER
# ═══════════════════════════════════════════════════════════════════

def node_synth_career(state: AstrologyState) -> dict:
    """
    D1 + D10 → HuggingFace LLM → Career reading.
    Key houses: 10th (karma bhava), 6th (service/employment), 1st (drive).
    Key planets: Sun (authority), Saturn (discipline), Mercury (intellect).
    """
    print("\n" + "─" * 60)
    print("[NODE 13] Synthesize Career  (HuggingFace LLM)")
    print("─" * 60)

    cd  = state["calc_data"]
    d1  = cd.get("d1", {})
    d10 = cd.get("d10", {})

    payload = {
        "D1_Rasi_CareerHouses": {
            "Lagna":      d1.get("lagna"),
            "House_10th": d1.get("houses", {}).get("House10"),
            "House_6th":  d1.get("houses", {}).get("House6"),
            "House_1st":  d1.get("houses", {}).get("House1"),
            "House_2nd":  d1.get("houses", {}).get("House2"),
        },
        "D1_CareerKarakas": {
            "Sun":     d1.get("planets", {}).get("Sun"),
            "Saturn":  d1.get("planets", {}).get("Saturn"),
            "Jupiter": d1.get("planets", {}).get("Jupiter"),
            "Mercury": d1.get("planets", {}).get("Mercury"),
            "Mars":    d1.get("planets", {}).get("Mars"),
            "Moon":    d1.get("planets", {}).get("Moon"),
        },
        "D10_Dashamsha_Planet_Signs": d10.get("planet_signs", {}),
        "D10_Dashamsha_House_Signs":  d10.get("house_signs", {}),
    }

    reading = _call_synthesis_llm(
        "Career & Professional Life", payload, cd.get("dasha", {})
    )
    print("  Career reading complete.")
    return {
        "readings": [reading],
        "log": ["[SYNTH_CAREER] HuggingFace career reading generated"],
    }


# ═══════════════════════════════════════════════════════════════════
# NODE 14 — FINAL REPORT COMPILER
# ═══════════════════════════════════════════════════════════════════

def node_final_report(state: AstrologyState) -> dict:
    """
    PURPOSE  : Assemble all domain readings into one complete report.
    LLM USE  : YES — one final HuggingFace call for an executive overview.
    EDGE IN  : ← synth_wealth, synth_health, synth_marriage, synth_career
               (LangGraph waits for all 4 before running this)
    EDGE OUT : → END
    """
    print("\n" + "─" * 60)
    print("[NODE 14] Final Report Compiler  (HuggingFace LLM)")
    print("─" * 60)

    cd    = state["calc_data"]
    d1    = cd.get("d1", {})
    dasha = cd.get("dasha", {})

    # ── Executive overview ─────────────────────────────────────────
    llm = _get_llm()
    planet_summary = {
        p: (
            f"Sign={v.get('sign','?')} | "
            f"House={v.get('house','?')} | "
            f"Nakshatra={v.get('nakshatra','?')} Pada={v.get('pada','?')}"
        )
        for p, v in d1.get("planets", {}).items()
    }

    exec_response = llm.invoke([
        SystemMessage(content=(
            "You are a Jyotish master writing the opening overview of a consultation report.\n"
            "Write EXACTLY 2 paragraphs:\n"
            "Paragraph 1: The native's core temperament and life purpose from the Lagna.\n"
            "Paragraph 2: The current life phase from the active Dasha lord.\n"
            "Be specific — name the lagna sign, dasha lord, and 2-3 planets by name.\n"
            "Do not repeat domain details. Write prose only."
        )),
        HumanMessage(content=(
            f"Birth: {state['birth_city']}, {state['birth_date']}, "
            f"{state['birth_time_str']} UTC{state['timezone_offset']}\n"
            f"Lagna: {d1.get('lagna', 'Unknown')}\n"
            f"Planets:\n{json.dumps(planet_summary, indent=2)}\n\n"
            f"Active Dasha:\n{json.dumps(dasha, indent=2, default=str)}"
        )),
    ])
    exec_text = (
        exec_response.content
        if hasattr(exec_response, "content") else str(exec_response)
    ).strip()

    # ── Chart data table ───────────────────────────────────────────
    chart_lines = [
        f"  Lagna (Ascendant): {d1.get('lagna', 'Unknown')}",
        "",
        "  PLANET POSITIONS  (D1 Rasi Chart — Lahiri Ayanamsa)",
        "  " + "─" * 70,
    ]
    for pname, pdata in d1.get("planets", {}).items():
        chart_lines.append(
            f"  {pname:<10} │ "
            f"Sign: {str(pdata.get('sign','?')):<16} │ "
            f"House: {str(pdata.get('house','?')):<9} │ "
            f"Nakshatra: {pdata.get('nakshatra','?')} "
            f"(Pada {pdata.get('pada','?')})"
        )
    chart_lines += [
        "",
        "  HOUSE SIGNS  (D1 Rasi Chart)",
        "  " + "─" * 70,
    ]
    for hname, hdata in d1.get("houses", {}).items():
        occ = ", ".join(hdata.get("planets_in_house", [])) or "empty"
        asp = ", ".join(hdata.get("aspected_by", [])) or "none"
        chart_lines.append(
            f"  {hname:<8} │ "
            f"Sign: {str(hdata.get('sign','?')):<16} │ "
            f"Occupants: {occ:<20} │ Aspected by: {asp}"
        )

    # ── Dasha summary ──────────────────────────────────────────────
    dasha_section = (
        "═" * 68 + "\n"
        "CURRENT VIMSHOTTARI DASHA PERIOD\n"
        "═" * 68 + "\n\n"
        + json.dumps(dasha, indent=2, default=str)
        + "\n"
    )

    # ── Model credit ───────────────────────────────────────────────
    model_note = (
        f"  LLM Backend : HuggingFace Inference API\n"
        f"  Model       : {HF_MODEL_ID}\n"
        f"  Ephemeris   : Swiss Ephemeris via VedAstro (Lahiri Ayanamsa)\n"
    )

    # ── Assemble full report ───────────────────────────────────────
    bar = "═" * 70
    sep = "\n" + "─" * 70 + "\n"

    header = (
        f"╔{bar}╗\n"
        f"║{'  VEDIC ASTROLOGY READING (JYOTISH KUNDALI ANALYSIS)'.center(70)}║\n"
        f"║{'  LangGraph · VedAstro · HuggingFace Inference API'.center(70)}║\n"
        f"╠{bar}╣\n"
        f"║  Birth City   : {state['birth_city']:<54}║\n"
        f"║  Birth Date   : {state['birth_date']:<54}║\n"
        f"║  Birth Time   : {state['birth_time_str']} (UTC{state['timezone_offset']})".ljust(71) + "║\n"
        f"║  Coordinates  : {state['latitude']:.4f}°N / {state['longitude']:.4f}°E".ljust(71) + "║\n"
        f"║  {'─' * 68}║\n"
        + "\n".join(f"║  {line:<68}║" for line in model_note.strip().split("\n")) + "\n"
        f"╚{bar}╝\n"
    )

    full_report = (
        header
        + sep
        + "═" * 68 + "\nEXECUTIVE OVERVIEW\n" + "═" * 68 + "\n\n"
        + exec_text
        + sep
        + "═" * 68 + "\nCHART DATA SUMMARY\n" + "═" * 68 + "\n\n"
        + "\n".join(chart_lines)
        + sep
        + dasha_section
        + sep
        + sep.join(state.get("readings", []))
        + "\n\n"
        + f"╔{bar}╗\n"
        + f"║{'  END OF READING'.center(70)}║\n"
        + f"╚{bar}╝\n"
    )

    print("  Final report assembled successfully.")
    return {
        "final_report": full_report,
        "log": ["[FINAL REPORT] Complete report assembled"],
    }


# ═══════════════════════════════════════════════════════════════════
# GRAPH ASSEMBLY
# ═══════════════════════════════════════════════════════════════════

def build_astrology_graph() -> StateGraph:
    """
    Assembles and compiles the LangGraph StateGraph.

    DEPENDENCY ENFORCEMENT THROUGH EDGES:

    Phase 1 — Sequential bootstrap:
      START → input_extractor → geocoder → d1_foundation
      Reason: geocoder NEEDS city name; d1_foundation NEEDS lat/lon/offset.

    Phase 2 — Parallel fan-out from d1_foundation:
      d1_foundation → {varga_d2, varga_d6, varga_d9, varga_d10, dasha}
      Reason: all 5 varga nodes are independent of each other and can
      call the HF API / VedAstro concurrently.  The _merge_dicts reducer
      safely accumulates all 5 results into calc_data.

    Phase 3 — Fan-in to varga_collector:
      {varga_d2, varga_d6, varga_d9, varga_d10, dasha} → varga_collector
      LangGraph holds this node until ALL 5 edges arrive.
      After this point: calc_data = {d1, d2, d6, d9, d10, dasha} — complete.

    Phase 4 — Parallel LLM synthesis:
      varga_collector → {synth_wealth, synth_health, synth_marriage, synth_career}
      4 concurrent HuggingFace Inference API calls, each with a curated
      domain-specific payload.

    Phase 5 — Fan-in to final_report:
      {synth_wealth, synth_health, synth_marriage, synth_career} → final_report
      Waits for all 4 readings (operator.add reducer merges them into a list).
      final_report calls the LLM one more time for the executive overview,
      then assembles the complete report string.
    """
    g = StateGraph(AstrologyState)

    # Register nodes
    g.add_node("input_extractor",  node_input_extractor)
    g.add_node("geocoder",         node_geocoder)
    g.add_node("d1_foundation",    node_d1_foundation)
    g.add_node("varga_d2",         node_varga_d2)
    g.add_node("varga_d6",         node_varga_d6)
    g.add_node("varga_d9",         node_varga_d9)
    g.add_node("varga_d10",        node_varga_d10)
    g.add_node("dasha",            node_dasha)
    g.add_node("varga_collector",  node_varga_collector)
    g.add_node("synth_wealth",     node_synth_wealth)
    g.add_node("synth_health",     node_synth_health)
    g.add_node("synth_marriage",   node_synth_marriage)
    g.add_node("synth_career",     node_synth_career)
    g.add_node("final_report",     node_final_report)

    # Phase 1: sequential bootstrap
    g.add_edge(START,             "input_extractor")
    g.add_edge("input_extractor", "geocoder")
    g.add_edge("geocoder",        "d1_foundation")

    # Phase 2: parallel fan-out
    g.add_edge("d1_foundation", "varga_d2")
    g.add_edge("d1_foundation", "varga_d6")
    g.add_edge("d1_foundation", "varga_d9")
    g.add_edge("d1_foundation", "varga_d10")
    g.add_edge("d1_foundation", "dasha")

    # Phase 3: fan-in gate
    g.add_edge("varga_d2",  "varga_collector")
    g.add_edge("varga_d6",  "varga_collector")
    g.add_edge("varga_d9",  "varga_collector")
    g.add_edge("varga_d10", "varga_collector")
    g.add_edge("dasha",     "varga_collector")

    # Phase 4: parallel synthesis
    g.add_edge("varga_collector", "synth_wealth")
    g.add_edge("varga_collector", "synth_health")
    g.add_edge("varga_collector", "synth_marriage")
    g.add_edge("varga_collector", "synth_career")

    # Phase 5: final fan-in
    g.add_edge("synth_wealth",   "final_report")
    g.add_edge("synth_health",   "final_report")
    g.add_edge("synth_marriage", "final_report")
    g.add_edge("synth_career",   "final_report")

    g.add_edge("final_report", END)

    return g.compile()


# ═══════════════════════════════════════════════════════════════════
# MAIN ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── HuggingFace API Token ──────────────────────────────────────
    # Free token: https://huggingface.co/settings/tokens
    #   export HUGGINGFACEHUB_API_TOKEN="hf_..."
    # Or uncomment the line below for quick local testing:
    # os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_..."

    if not os.environ.get("HUGGINGFACEHUB_API_TOKEN"):
        print("[ERROR] HUGGINGFACEHUB_API_TOKEN is not set.")
        print()
        print("  1. Get a FREE token at: https://huggingface.co/settings/tokens")
        print("  2. Run: export HUGGINGFACEHUB_API_TOKEN='hf_...'")
        print()
        print("  To switch models, edit HF_MODEL_ID at the top of main.py.")
        print("  Free options (no approval): mistralai/Mistral-7B-Instruct-v0.3")
        print("                              HuggingFaceH4/zephyr-7b-beta")
        exit(1)

    print(f"  Using HuggingFace model: {HF_MODEL_ID}")

    # ── Demo birth data ────────────────────────────────────────────
    # Vadodara, November 5 2000, 4:04 PM IST
    TEST_QUERY = (
        "I was born on November 5, 2000 at 4:04 PM "
        "in Vadodara, India. "
        "Please give me a complete Vedic astrology reading covering "
        "wealth, health, marriage, and career."
    )

    print("╔" + "═" * 70 + "╗")
    print("║" + "  VEDIC ASTROLOGY PREDICTION SYSTEM".center(70) + "║")
    print("║" + "  LangGraph + VedAstro + HuggingFace Inference API".center(70) + "║")
    print("╚" + "═" * 70 + "╝")
    print(f"\nQuery  : {TEST_QUERY}")
    print(f"Model  : {HF_MODEL_ID}\n")

    app = build_astrology_graph()
    print("Graph compiled successfully. Starting pipeline…\n")

    initial_state: AstrologyState = {
        "user_query":      TEST_QUERY,
        "birth_date":      "",
        "birth_time_str":  "",
        "birth_city":      "",
        "latitude":        0.0,
        "longitude":       0.0,
        "timezone_offset": "",
        "calc_data":       {},
        "readings":        [],
        "log":             [],
        "final_report":    "",
    }

    result = app.invoke(initial_state)

    # ── Print report ───────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(result["final_report"])

    # ── Save to disk ───────────────────────────────────────────────
    report_path = "vedic_reading_report.txt"
    log_path    = "vedic_reading_log.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(result["final_report"])
    print(f"\n✓ Report saved → {report_path}")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"EXECUTION LOG\n{'=' * 60}\n\n")
        for i, entry in enumerate(result["log"], 1):
            f.write(f"{i:03d}. {entry}\n")
    print(f"✓ Log saved    → {log_path}")

    print("\n" + "─" * 60)
    print("EXECUTION SUMMARY")
    print("─" * 60)
    for entry in result["log"]:
        print(f"  • {entry}")