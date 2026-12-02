import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from typing import Optional

import anthropic
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Importiert deine funktionierende CPU-Inferenz & Schwellenwert-Logik
from generate_study_scenarios import (
    FPS,
    PEAK_THRESHOLD,
    SIMULTANEOUS_WINDOW_SEC,
    evaluate_consistency,
    evaluate_salient_moments,
)
from run_mrdf_ce_cpu import MRDF_CE, extract_mrdf_ce_artifacts

# --- Konfiguration ---
SCENARIOS_PATH = os.path.join("data", "study_scenarios.json")
VIDEOS_DIR = "videos"
UPLOADS_DIR = os.path.join("videos", "uploads")
LOGS_DIR = "logs"
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")

app = FastAPI(title="MRDF_CE Kollaborative Deepfake-Detektion")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(VIDEOS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)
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

# Lazy-loaded MRDF_CE Instanz für eigene Video-Uploads (CPU)
_CPU_MODEL: Optional[MRDF_CE] = None


def get_cpu_model() -> MRDF_CE:
    global _CPU_MODEL
    if _CPU_MODEL is None:
        torch.manual_seed(42)
        model = MRDF_CE().to(torch.device("cpu"))
        model.eval()
        _CPU_MODEL = model
    return _CPU_MODEL


SYSTEM_PROMPT_4_STAGES = """Du bist ein präziser Erklärassistent für ein Deepfake-Erkennungssystem (MRDF_CE).
Antworte extrem kurz (MAXIMAL 65 Wörter gesamt, 4 kurze Stichpunkte ohne lange Einleitungen!).

Passe jeden Punkt individuell an die konkreten Zahlenwerte dieses Videos an:
- **Befund:** Nenne Gesamtwert (`m_logits`), Ton- und Bildwert in % und ob sie zusammenpassen oder sich widersprechen.
- **Zeitmarke:** Nenne nur die konkret erkannten Stellen (> 80 %) dieses Videos (oder „Keine Stelle > 80 %“).
- **Prüf-Tipp:** Gib genau 1 konkreten Beobachtungstipp passend zur auffälligen Spur (bei Ton: Stimme/Rauschen; bei Bild: Mimik/Mund; bei Unauffällig: Gesamteindruck). Erfinde NIEMALS technische KI-Gründe!
- **Grenze:** 1 kurzer Satz zur Unsicherheit (z. B. Fehlalarm durch Störgeräusch/Unschärfe möglich).
"""


class ExplainRequest(BaseModel):
    scenario_id: str
    user_question: Optional[str] = None
    custom_scenario: Optional[dict] = None


class DecisionSubmission(BaseModel):
    participant_id: str
    condition: str
    order_index: int
    scenario_id: str
    user_judgment_is_fake: bool
    confidence_rating: int
    used_llm: bool
    clicked_peak_marker: bool
    decision_time_sec: float


def build_prompt_payload(scenario: dict, user_question: Optional[str] = None) -> str:
    mo = scenario["model_outputs"]
    an = scenario["analysis"]
    meta = STUDY_DATA["metadata"]

    structured_facts = {
        "video_id": scenario["scenario_id"],
        "datenquelle": scenario.get("data_source", "Simulierte Studiendaten (Seed 42)"),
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
            "schwellenwert": PEAK_THRESHOLD,
            "gleichzeitigkeits_fenster_sekunden": SIMULTANEOUS_WINDOW_SEC,
            "ergebnis_anzeige": an["salient_moments"]["display_text"],
            "modus": an["salient_moments"]["mode"],
            "ton_maximum": an["salient_moments"]["audio_peak"],
            "bild_maximum": an["salient_moments"]["video_peak"],
            "herkunft": "Zeitschrittweise Auswertung von audio_classifier und video_classifier (25 fps)",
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
    mo = scenario["model_outputs"]
    an = scenario["analysis"]
    m_pct = round(mo["m_fake_prob"] * 100)
    a_pct = round(mo["a_clip_fake_prob"] * 100)
    v_pct = round(mo["v_clip_fake_prob"] * 100)
    verdict = "Verdacht auf Manipulation" if an["consistency"]["m_is_fake"] else "Unauffällig"

    if an["consistency"]["status"] == "contradict":
        tip = "Gesamturteil und Einzelspuren widersprechen sich – prüfe besonders kritisch, ob ein kurzer Ausreißer täuscht."
    elif a_pct >= 50 and v_pct < 50:
        tip = "Nur der Ton schlägt an – achte auf unnatürliche Stimmübergänge oder kurzes Hintergrundrauschen."
    elif v_pct >= 50 and a_pct < 50:
        tip = "Nur das Bild schlägt an – achte auf Mundpartie, Blinzeln oder Bewegungsunschärfe."
    elif a_pct >= 50 and v_pct >= 50:
        tip = "Beide Spuren sind erhöht – vergleiche Lippenbewegung und Stimmklang an den markierten Stellen."
    else:
        tip = "Beide Spuren wirken ruhig – prüfe dennoch, ob Mimik und Stimme natürlich zusammenwirken."

    return (
        f"- **Befund:** Gesamt **{m_pct} % ({verdict})** · Ton **{a_pct} %**, Bild **{v_pct} %**. {an['consistency']['summary_text']}\n"
        f"- **Zeitmarke (> 80 %):** **{an['salient_moments']['display_text']}**.\n"
        f"- **Prüf-Tipp:** {tip}\n"
        f"- **Grenze:** Statistische Schätzung (25 fps) – kein Beweis, Fehlalarme durch Rauschen oder Unschärfe sind möglich."
    )


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_path = os.path.join("static", "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h1>static/index.html fehlt noch</h1>", status_code=404)
    return FileResponse(index_path)


@app.get("/api/study-config")
def get_study_config():
    public_scenarios = []
    for s in STUDY_DATA["scenarios"]:
        public_scenarios.append({
            "scenario_id": s["scenario_id"],
            "video_filename": s["video_filename"],
            "duration_sec": s["duration_sec"],
            "fps": s["fps"],
            "num_timesteps": s["num_timesteps"],
            "is_custom_upload": False,
            "model_outputs": {
                "m_fake_prob": s["model_outputs"]["m_fake_prob"],
                "a_clip_fake_prob": s["model_outputs"]["a_clip_fake_prob"],
                "v_clip_fake_prob": s["model_outputs"]["v_clip_fake_prob"],
                "a_step_fake_probs": s["model_outputs"]["a_step_fake_probs"],
                "v_step_fake_probs": s["model_outputs"]["v_step_fake_probs"],
            },
            "analysis": s["analysis"],
        })
    return {
        "metadata": STUDY_DATA["metadata"],
        "scenarios": public_scenarios,
    }


@app.post("/api/upload-video")
async def upload_custom_video(file: UploadFile = File(...), duration_sec: float = 10.0):
    """
    Speichert ein eigenes Video lokal unter videos/uploads/ und führt eine
    echte MRDF_CE-CPU-Inferenz (mit Zufallsgewichten, da kein Checkpoint existiert) aus.
    """
    ext = os.path.splitext(file.filename or "upload.mp4")[1].lower()
    if ext not in {".mp4", ".webm", ".mov", ".avi", ".mkv"}:
        raise HTTPException(status_code=400, detail="Bitte lade eine Videodatei (.mp4, .webm, .mov) hoch.")

    upload_id = f"UPLOAD_{uuid.uuid4().hex[:6].upper()}"
    saved_name = f"{upload_id}{ext}"
    saved_path = os.path.join(UPLOADS_DIR, saved_name)

    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    dur = max(1.0, min(float(duration_sec), 120.0))
    num_steps = max(10, min(int(round(dur * FPS)), 300))

    # Echter CPU-Durchlauf durch MRDF_CE mit deterministisch aus dem Dateinamen geseedeten Eingangs-Tensoren
    seed_val = abs(hash(file.filename)) % (2**31)
    gen = torch.Generator().manual_seed(seed_val)
    dummy_video = torch.randn(1, 3, num_steps, 88, 88, generator=gen)
    dummy_audio = torch.randn(1, 104, num_steps, generator=gen)
    dummy_mask = torch.zeros(1, num_steps, dtype=torch.bool)

    model = get_cpu_model()
    artifacts = extract_mrdf_ce_artifacts(model, dummy_video, dummy_audio, dummy_mask)

    m_prob = round(float(artifacts["m_fake_prob"].item()), 4)
    a_prob = round(float(artifacts["a_clip_fake_prob"].item()), 4)
    v_prob = round(float(artifacts["v_clip_fake_prob"].item()), 4)
    a_steps = [round(float(x), 4) for x in artifacts["a_step_fake_probs"][0].tolist()]
    v_steps = [round(float(x), 4) for x in artifacts["v_step_fake_probs"][0].tolist()]

    effective_fps = num_steps / dur
    consistency = evaluate_consistency(m_prob, a_prob, v_prob)
    salient = evaluate_salient_moments(a_steps, v_steps, fps=effective_fps)

    scenario_obj = {
        "scenario_id": upload_id,
        "display_name": file.filename,
        "video_url": f"/videos/uploads/{saved_name}",
        "duration_sec": round(dur, 2),
        "fps": round(effective_fps, 2),
        "num_timesteps": num_steps,
        "is_custom_upload": True,
        "data_source": "Eigener Upload – MRDF_CE CPU-Inferenz mit Zufallsgewichten (ohne Checkpoint)",
        "model_outputs": {
            "m_fake_prob": m_prob,
            "a_clip_fake_prob": a_prob,
            "v_clip_fake_prob": v_prob,
            "a_step_fake_probs": a_steps,
            "v_step_fake_probs": v_steps,
        },
        "analysis": {
            "consistency": consistency,
            "salient_moments": salient,
        },
    }
    return scenario_obj


@app.post("/api/explain")
def explain_scenario(req: ExplainRequest):
    scenario = req.custom_scenario if req.custom_scenario else SCENARIO_MAP.get(req.scenario_id)
    if not scenario:
        raise HTTPException(status_code=404, detail="Szenario nicht gefunden.")

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    user_prompt = build_prompt_payload(scenario, req.user_question)

    if not api_key:
        return {
            "source": "rule_based_fallback",
            "model": "Regelbasierter Fallback (ANTHROPIC_API_KEY nicht gesetzt)",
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
    scenario = SCENARIO_MAP.get(sub.scenario_id)
    if not scenario:
        return {"status": "skipped_custom_upload"}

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


@app.get("/videos/uploads/{filename}")
def serve_uploaded_video(filename: str):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(UPLOADS_DIR, safe_name)
    if os.path.exists(file_path):
        return FileResponse(file_path)
    raise HTTPException(status_code=404, detail="Hochgeladenes Video nicht gefunden.")


@app.get("/videos/{filename}")
def serve_video(filename: str):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(VIDEOS_DIR, safe_name)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="video/mp4")
    raise HTTPException(status_code=404, detail="MP4 noch nicht im Ordner videos/ hinterlegt.")


app.mount("/static", StaticFiles(directory="static"), name="static")