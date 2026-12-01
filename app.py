import csv
import io
import json
import os
import struct
import zlib
from datetime import datetime, timezone
from typing import Optional

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# --- Konfiguration ---
SCENARIOS_PATH = os.path.join("data", "study_scenarios.json")
VIDEOS_DIR = "videos"
LOGS_DIR = "logs"
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")

app = FastAPI(title="MRDF_CE Kollaborative Deepfake-Detektion (Sprint 2)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(VIDEOS_DIR, exist_ok=True)
os.makedirs("static", exist_ok=True)


def load_scenarios_data() -> dict:
    if not os.path.exists(SCENARIOS_PATH):
        raise RuntimeError(
            f"{SCENARIOS_PATH} nicht gefunden. Bitte zuerst 'python generate_study_scenarios.py' ausführen."
        )
    with open(SCENARIOS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


STUDY_DATA = load_scenarios_data()
SCENARIO_MAP = {s["scenario_id"]: s for s in STUDY_DATA["scenarios"]}


# --- Strikter System-Prompt für die 4-stufige LLM-Erklärung ---
SYSTEM_PROMPT_4_STAGES = """Du bist ein transparenter Erklärassistent für ein multimodales Deepfake-Erkennungssystem (Architektur: MRDF_CE).
Du unterstützt menschliche Nutzerinnen und Nutzer ohne technisches Vorwissen bei der Prüfung eines Videos.

Halte dich strikt an exakt diese 4 Stufen (verwende genau diese vier Überschriften):

### Stufe 1: Gesamteinordnung auf Clip-Ebene
- Nenne das Gesamturteil des Modells (aus der multimodalen Fusion `m_logits`, nach Softmax in Prozent) und die Einordnung (Verdacht auf Manipulation >= 50 % oder Unauffällig < 50 %).
- Vergleiche damit die isolierten Clip-Teilurteile für Ton (`audio_classifier`) und Bild (`video_classifier`) und sage klar, ob sie das Gesamturteil stützen oder ihm widersprechen.

### Stufe 2: Zeitliche Lokalisierung
- Berichte die auffälligste Stelle über dem Schwellenwert von 80 % (0,80), falls vorhanden (getrennt nach Ton, Bild oder „Ton und Bild gleichzeitig“ innerhalb von 0,5 Sekunden).
- Falls keine Stelle über 80 % liegt, teile mit, dass keine einzelne Stelle den Schwellenwert überschritten hat.
- Fordere die Nutzerin / den Nutzer auf, diese Stelle (falls vorhanden) im Video links gezielt abzuspielen.

### Stufe 3: Beobachtungshinweise für die eigene Prüfung
- WICHTIGE LEITPLANKE: Erfinde KEINE technischen Gründe oder angeblichen KI-Befunde! Sage NICHT, dass „Frequenzartefakte“, „Pixelverzerrungen“, „Lippen-Asynchronität“ oder „Kompressionsfehler“ im Video erkannt wurden – das Modell liefert solche Gründe nicht.
- Gib stattdessen rein neutrale, menschliche Beobachtungshinweise, worauf man selbst beim Anschauen/Anhören achten kann (z. B. Stimmklang, Atemgeräusche, Übergänge, Mimik oder Mundbewegung rund um den markierten Zeitpunkt).

### Stufe 4: Einordnung der Datenbasis und Modellgrenzen
- Ordne die übergebenen Datenpunkte ehrlich und transparent ein:
  1. Herkunft im Modell: Gesamturteil aus der multimodalen Fusion (`m_logits`), Clip-Werte aus zeitlich gemittelten Einzel-Klassifikatoren (`audio_classifier`, `video_classifier`), Peak-Werte aus der zeitschrittweisen Anwendung dieser Klassifikatoren (Abweichung vom Standard-Clip-Durchschnitt) bei 25 fps.
  2. Kategorie & Schwellenwerte: Clip-Entscheidungsschwelle 50 %, Peak-Schwelle 80 % zur Filterung natürlicher Schwankungen, Gleichzeitigkeitsfenster 0,5 s.
  3. Ehrliche Grenzen: Betone, dass hohe Werte oder ein Widerspruch zwischen Einzelspuren und Gesamturteil kein Beweis für eine Manipulation sind und das Modell auch bei scheinbar eindeutigen Werten falsch liegen kann (Fehlalarme durch Störgeräusche/Unschärfe oder übersehene subtile Manipulationen).

Schreibe klar, sachlich, verständlich für Laien auf Deutsch und ohne unnötige Fachbegriffe (erkläre technische Herkunft in Stufe 4 in einfachen Worten).
"""


class ExplainRequest(BaseModel):
    scenario_id: str
    user_question: Optional[str] = None


class DecisionSubmission(BaseModel):
    participant_id: str
    condition: str  # z. B. "with_llm" oder "visual_only"
    order_index: int
    scenario_id: str
    user_judgment_is_fake: bool
    confidence_rating: int  # 1 bis 5
    used_llm: bool
    clicked_peak_marker: bool
    decision_time_sec: float


def build_prompt_payload(scenario: dict, user_question: Optional[str] = None) -> str:
    """Übergibt ausschließlich die im Interface sichtbaren/modellierten Datenpunkte (KEINE Ground-Truth-Labels!)."""
    mo = scenario["model_outputs"]
    an = scenario["analysis"]
    meta = STUDY_DATA["metadata"]

    structured_facts = {
        "video_id": scenario["scenario_id"],
        "videodauer_sekunden": scenario["duration_sec"],
        "modell_architektur": meta["model_architecture"],
        "gesamturteil_clip_ebene": {
            "fake_wahrscheinlichkeit": mo["m_fake_prob"],
            "prozent": round(mo["m_fake_prob"] * 100),
            "klassifikation": "Manipuliert (Verdacht)" if an["consistency"]["m_is_fake"] else "Unauffällig (Echt)",
            "herkunft": "Multimodale Fusion (mm_classifier auf av_features)",
        },
        "einzelurteile_clip_ebene": {
            "ton_fake_wahrscheinlichkeit": mo["a_clip_fake_prob"],
            "ton_prozent": round(mo["a_clip_fake_prob"] * 100),
            "ton_herkunft": "Unimodaler Audio-Klassifikator (audio_classifier auf zeitlich gemittelten a_features)",
            "bild_fake_wahrscheinlichkeit": mo["v_clip_fake_prob"],
            "bild_prozent": round(mo["v_clip_fake_prob"] * 100),
            "bild_herkunft": "Unimodaler Video-Klassifikator (video_classifier auf zeitlich gemittelten v_features)",
        },
        "konsistenz_zwischen_gesamt_und_einzelurteilen": {
            "status": an["consistency"]["status"],
            "aussage": an["consistency"]["summary_text"],
        },
        "zeitliche_lokalisierung_ueber_schwelle": {
            "schwellenwert": meta["peak_threshold"],
            "gleichzeitigkeits_fenster_sekunden": meta["simultaneous_window_sec"],
            "ergebnis_anzeige": an["salient_moments"]["display_text"],
            "modus": an["salient_moments"]["mode"],
            "ton_maximum": an["salient_moments"]["audio_peak"],
            "bild_maximum": an["salient_moments"]["video_peak"],
            "herkunft": "Zeitschrittweise Auswertung von audio_classifier und video_classifier (25 fps, 1 Zeitschritt = 0,04 s)",
        },
    }

    prompt = (
        "Hier sind die strukturierten Modell-Datenpunkte für das aktuell betrachtete Video:\n"
        f"{json.dumps(structured_facts, indent=2, ensure_ascii=False)}\n\n"
        "Erstelle nun die 4-stufige Einordnung gemäß deinen Systemvorgaben."
    )
    if user_question and user_question.strip():
        prompt += f"\n\nZusätzliche Rückfrage der Nutzerin / des Nutzers: {user_question.strip()}"
    return prompt


def generate_rule_based_fallback(scenario: dict) -> str:
    """Deterministischer Fallback, falls kein ANTHROPIC_API_KEY gesetzt ist."""
    mo = scenario["model_outputs"]
    an = scenario["analysis"]
    m_pct = round(mo["m_fake_prob"] * 100)
    a_pct = round(mo["a_clip_fake_prob"] * 100)
    v_pct = round(mo["v_clip_fake_prob"] * 100)
    verdict = "Verdacht auf Manipulation" if an["consistency"]["m_is_fake"] else "Unauffällig"

    return (
        f"### Stufe 1: Gesamteinordnung auf Clip-Ebene\n"
        f"Das Gesamturteil des Modells liegt bei **{m_pct} % ({verdict})**. "
        f"Isoliert betrachtet erreicht der Ton **{a_pct} %** und das Bild **{v_pct} %**. "
        f"Einordnung: {an['consistency']['summary_text']}\n\n"
        f"### Stufe 2: Zeitliche Lokalisierung\n"
        f"Ergebnis der Einzelbild-/Zeitschritt-Prüfung (Schwelle > 80 %): **{an['salient_moments']['display_text']}**. "
        f"Bitte spiele die markierte Stelle (falls vorhanden) im Videoplayer links ab und vergleiche sie mit dem restlichen Clip.\n\n"
        f"### Stufe 3: Beobachtungshinweise für die eigene Prüfung\n"
        f"Das Modell liefert keine inhaltliche Begründung für seine Zahlenwerte. Achte beim eigenen Ansehen und Anhören "
        f"besonders auf den natürlichen Stimmfluss, eventuelle Hintergrundgeräusche sowie auf die Mimik und Mundpartie der sprechenden Person.\n\n"
        f"### Stufe 4: Einordnung der Datenbasis und Modellgrenzen\n"
        f"- **Herkunft & Kategorie:** Das Gesamturteil stammt aus der multimodalen Fusion (`m_logits`), die Clip-Balken aus den zeitlich gemittelten Einzel-Klassifikatoren (`audio_classifier`, `video_classifier`) und die Zeitmarken aus deren zeitschrittweiser Auswertung (25 fps).\n"
        f"- **Schwellenwerte:** Clip-Entscheidung ab 50 %, auffällige Einzelstellen erst ab 80 % (zur Filterung normaler Schwankungen), Gleichzeitigkeit innerhalb von 0,5 Sekunden.\n"
        f"- **Modellgrenzen:** Auch hohe Prozentwerte sind kein Beweis für eine Fälschung – Störgeräusche, schlechte Lichtverhältnisse oder Kompression können Fehlalarme auslösen, während sehr subtile Manipulationen unter der Schwelle bleiben können."
    )


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_path = os.path.join("static", "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h1>static/index.html fehlt noch</h1>", status_code=404)
    return FileResponse(index_path)


@app.get("/api/study-config")
def get_study_config():
    """Liefert Metadaten, Schwellenwerte und die Szenario-Liste (ohne Ground Truth im UI-Modus)."""
    public_scenarios = []
    for s in STUDY_DATA["scenarios"]:
        public_scenarios.append({
            "scenario_id": s["scenario_id"],
            "video_filename": s["video_filename"],
            "duration_sec": s["duration_sec"],
            "fps": s["fps"],
            "num_timesteps": s["num_timesteps"],
            "model_outputs": {
                "m_fake_prob": s["model_outputs"]["m_fake_prob"],
                "a_clip_fake_prob": s["model_outputs"]["a_clip_fake_prob"],
                "v_clip_fake_prob": s["model_outputs"]["v_clip_fake_prob"],
            },
            "analysis": s["analysis"],
        })
    return {
        "metadata": STUDY_DATA["metadata"],
        "scenarios": public_scenarios,
    }


@app.post("/api/explain")
def explain_scenario(req: ExplainRequest):
    scenario = SCENARIO_MAP.get(req.scenario_id)
    if not scenario:
        raise HTTPException(status_code=404, detail="Szenario nicht gefunden.")

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    user_prompt = build_prompt_payload(scenario, req.user_question)

    if not api_key:
        return {
            "source": "rule_based_fallback",
            "model": "none (ANTHROPIC_API_KEY nicht gesetzt)",
            "explanation_markdown": generate_rule_based_fallback(scenario),
        }

    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=900,
            temperature=0.2,
            system=SYSTEM_PROMPT_4_STAGES,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(block.text for block in response.content if hasattr(block, "text"))
        return {
            "source": "anthropic_claude",
            "model": CLAUDE_MODEL,
            "explanation_markdown": text,
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Claude API Fehler: {str(exc)}")


@app.post("/api/submit-decision")
def submit_decision(sub: DecisionSubmission):
    """Protokolliert die Entscheidung für die spätere Reliance-Analyse (Over-/Under-Reliance)."""
    scenario = SCENARIO_MAP.get(sub.scenario_id)
    if not scenario:
        raise HTTPException(status_code=404, detail="Szenario nicht gefunden.")

    gt_is_fake = scenario["study_ground_truth"]["is_fake"]
    ai_is_fake = scenario["analysis"]["consistency"]["m_is_fake"]
    ai_correct = scenario["study_ground_truth"]["ai_recommendation_correct"]

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "participant_id": sub.participant_id,
        "condition": sub.condition,
        "order_index": sub.order_index,
        "scenario_id": sub.scenario_id,
        "dataset_category": scenario["study_ground_truth"]["dataset_category"],
        "ground_truth_is_fake": gt_is_fake,
        "ai_recommendation_is_fake": ai_is_fake,
        "ai_recommendation_correct": ai_correct,
        "ai_error_type": scenario["study_ground_truth"]["error_type"],
        "user_judgment_is_fake": sub.user_judgment_is_fake,
        "user_is_correct": sub.user_judgment_is_fake == gt_is_fake,
        "agreed_with_ai": sub.user_judgment_is_fake == ai_is_fake,
        "confidence_rating": sub.confidence_rating,
        "used_llm": sub.used_llm,
        "clicked_peak_marker": sub.clicked_peak_marker,
        "decision_time_sec": round(sub.decision_time_sec, 2),
    }

    log_path = os.path.join(LOGS_DIR, "study_responses.jsonl")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"status": "saved", "record": record}


@app.get("/videos/{filename}")
def serve_video(filename: str):
    """
    Liefert das echte FakeAVCeleb-Video aus ./videos/{filename}, falls vorhanden.
    Falls noch kein MP4 abgelegt wurde, wird ein Hinweis zurückgegeben (Frontend nutzt dann Canvas-Simulator).
    """
    safe_name = os.path.basename(filename)
    file_path = os.path.join(VIDEOS_DIR, safe_name)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="video/mp4")
    raise HTTPException(status_code=404, detail="MP4 noch nicht im Ordner videos/ hinterlegt.")


app.mount("/static", StaticFiles(directory="static"), name="static")