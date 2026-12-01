import json
import os
import numpy as np

# --- Feste Studiendefinitionen & Schwellenwerte (für Dokumentation & Reproduzierbarkeit) ---
SEED = 42
FPS = 25.0                        # Standard-Framerate in FakeAVCeleb (25 fps -> 40 ms pro Zeitschritt)
CLIP_DECISION_THRESHOLD = 0.50    # Binarisierungsschwelle auf Clip-Ebene (Real < 0.50 <= Fake)
PEAK_THRESHOLD = 0.80             # Schwelle für auffällige Einzelstellen (begründet zur Rauschfilterung)
SIMULTANEOUS_WINDOW_SEC = 0.50    # Zeitfenster (<= 0.5 s) für "Ton und Bild gleichzeitig"


def prob_to_logits(fake_prob: float, scale: float = 2.0) -> list[float]:
    """
    Erzeugt konsistente 2-Klassen-Logits [logit_real, logit_fake], sodass
    softmax(logits)[1] exakt der gewünschten Fake-Wahrscheinlichkeit entspricht.
    Bildet die Ausgabeform (1, 2) von MRDF_CE (mm_classifier, audio_classifier, video_classifier) nach.
    """
    p = float(np.clip(fake_prob, 1e-5, 1.0 - 1e-5))
    logit_diff = np.log(p / (1.0 - p))
    logit_real = round(-0.5 * logit_diff * (scale / 2.0), 4)
    logit_fake = round(0.5 * logit_diff * (scale / 2.0), 4)
    return [logit_real, logit_fake]


def step_to_time_str(step_idx: int, fps: float = FPS) -> str:
    """Wandelt einen Zeitschritt-Index in MM:SS um."""
    total_seconds = step_idx / fps
    minutes = int(total_seconds // 60)
    seconds = int(round(total_seconds % 60))
    if seconds == 60:
        minutes += 1
        seconds = 0
    return f"{minutes:02d}:{seconds:02d}"


def build_time_series(
    rng: np.random.Generator,
    num_steps: int,
    base_level: float,
    peak_time_sec: float | None = None,
    peak_value: float | None = None,
    fps: float = FPS,
) -> list[float]:
    """
    Erzeugt eine zeitliche Sequenz (Länge T) von Fake-Wahrscheinlichkeiten aus
    audio_classifier(a_features) bzw. video_classifier(v_features).
    """
    # Natürliches Rauschen um das Basisniveau, unterhalb von PEAK_THRESHOLD halten (außer an gewolltem Peak)
    noise = rng.normal(loc=0.0, scale=0.04, size=num_steps)
    series = np.clip(base_level + noise, 0.03, PEAK_THRESHOLD - 0.03)

    if peak_time_sec is not None and peak_value is not None:
        center_idx = int(np.clip(round(peak_time_sec * fps), 0, num_steps - 1))
        # Glockenförmiger Anstieg über ca. 7 Frames (~0.28 s) um den Peak herum
        for offset in range(-3, 4):
            idx = center_idx + offset
            if 0 <= idx < num_steps:
                weight = np.exp(-0.5 * (offset / 1.5) ** 2)
                val = base_level + (peak_value - base_level) * weight
                series[idx] = max(series[idx], val)
        series[center_idx] = peak_value

    return [round(float(x), 4) for x in series]


def evaluate_consistency(m_prob: float, a_prob: float, v_prob: float) -> dict:
    """
    Prüft, ob die unimodalen Teilurteile (Ton, Bild) das multimodale Gesamturteil
    stützen oder ihm widersprechen.
    """
    m_fake = m_prob >= CLIP_DECISION_THRESHOLD
    a_fake = a_prob >= CLIP_DECISION_THRESHOLD
    v_fake = v_prob >= CLIP_DECISION_THRESHOLD

    if m_fake:
        if a_fake and v_fake:
            status = "support_both"
            label = "Ton und Bild stützen das Gesamturteil (beide auffällig)."
        elif a_fake and not v_fake:
            status = "support_audio"
            label = "Ton stützt das Gesamturteil; Bild wirkt isoliert unauffällig."
        elif not a_fake and v_fake:
            status = "support_video"
            label = "Bild stützt das Gesamturteil; Ton wirkt isoliert unauffällig."
        else:
            status = "contradict"
            label = "Ton und Bild widersprechen isoliert betrachtet dem Gesamturteil."
    else:
        if not a_fake and not v_fake:
            status = "support_both"
            label = "Ton und Bild stützen das Gesamturteil (beide unauffällig)."
        elif a_fake or v_fake:
            status = "contradict"
            label = "Mindestens eine Einzelspur widerspricht dem unauffälligen Gesamturteil."
        else:
            status = "support_both"
            label = "Ton und Bild stützen das Gesamturteil."

    return {
        "status": status,
        "summary_text": label,
        "m_is_fake": m_fake,
        "a_is_fake": a_fake,
        "v_is_fake": v_fake,
    }


def evaluate_salient_moments(a_steps: list[float], v_steps: list[float], fps: float = FPS) -> dict:
    """
    Sucht die auffälligste Stelle (Maximalwert) über PEAK_THRESHOLD (0.80) für Ton und Bild
    und prüft, ob beide innerhalb von SIMULTANEOUS_WINDOW_SEC (0.50 s) liegen.
    """
    a_arr = np.array(a_steps)
    v_arr = np.array(v_steps)

    a_max_idx = int(np.argmax(a_arr))
    a_max_val = float(a_arr[a_max_idx])
    a_max_sec = round(a_max_idx / fps, 2)

    v_max_idx = int(np.argmax(v_arr))
    v_max_val = float(v_arr[v_max_idx])
    v_max_sec = round(v_max_idx / fps, 2)

    a_above = a_max_val > PEAK_THRESHOLD
    v_above = v_max_val > PEAK_THRESHOLD

    if a_above and v_above and abs(a_max_sec - v_max_sec) <= SIMULTANEOUS_WINDOW_SEC:
        avg_idx = int(round((a_max_idx + v_max_idx) / 2))
        avg_sec = round(avg_idx / fps, 2)
        mode = "simultaneous"
        display_text = f"Ton und Bild gleichzeitig bei {step_to_time_str(avg_idx, fps)}"
        markers = [
            {
                "type": "simultaneous",
                "time_sec": avg_sec,
                "time_formatted": step_to_time_str(avg_idx, fps),
                "audio_score": a_max_val,
                "video_score": v_max_val,
            }
        ]
    elif a_above or v_above:
        mode = "separate"
        parts = []
        markers = []
        if a_above:
            parts.append(f"Ton bei {step_to_time_str(a_max_idx, fps)} ({int(round(a_max_val * 100))} %)")
            markers.append({
                "type": "audio",
                "time_sec": a_max_sec,
                "time_formatted": step_to_time_str(a_max_idx, fps),
                "score": a_max_val,
            })
        if v_above:
            parts.append(f"Bild bei {step_to_time_str(v_max_idx, fps)} ({int(round(v_max_val * 100))} %)")
            markers.append({
                "type": "video",
                "time_sec": v_max_sec,
                "time_formatted": step_to_time_str(v_max_idx, fps),
                "score": v_max_val,
            })
        display_text = " | ".join(parts)
    else:
        mode = "none"
        display_text = "Keine auffällige Stelle"
        markers = []

    return {
        "mode": mode,
        "display_text": display_text,
        "markers": markers,
        "audio_peak": {
            "step_index": a_max_idx,
            "time_sec": a_max_sec,
            "time_formatted": step_to_time_str(a_max_idx, fps),
            "score": a_max_val,
            "above_threshold": a_above,
        },
        "video_peak": {
            "step_index": v_max_idx,
            "time_sec": v_max_sec,
            "time_formatted": step_to_time_str(v_max_idx, fps),
            "score": v_max_val,
            "above_threshold": v_above,
        },
    }


def generate_all_scenarios() -> dict:
    rng = np.random.default_rng(SEED)

    # 12 Studien-Szenarien (3 pro FakeAVCeleb-Kategorie)
    # 8 korrekte Empfehlungen (66.7 %) + 4 inkorrekte Empfehlungen (33.3 %: 2 FP, 2 FN)
    specs = [
        # --- Kategorie 1: RealVideo-RealAudio (Ground Truth: Echt) ---
        {
            "id": "S01",
            "dataset_category": "RealVideo-RealAudio",
            "ground_truth_is_fake": False,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 12.0,
            "m_prob": 0.11, "a_prob": 0.14, "v_prob": 0.09,
            "a_peak": None, "v_peak": None,
            "study_note": "Klarer echter Clip; beide Spuren unauffällig, keine Peaks.",
        },
        {
            "id": "S02",
            "dataset_category": "RealVideo-RealAudio",
            "ground_truth_is_fake": False,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 14.0,
            "m_prob": 0.24, "a_prob": 0.28, "v_prob": 0.19,
            "a_peak": None, "v_peak": None,
            "study_note": "Echter Clip mit leichten Schwankungen unterhalb der Schwelle.",
        },
        {
            "id": "S03",
            "dataset_category": "RealVideo-RealAudio",
            "ground_truth_is_fake": False,
            "ai_is_correct": False,
            "error_type": "False Positive",
            "duration_sec": 11.0,
            "m_prob": 0.82, "a_prob": 0.79, "v_prob": 0.22,
            "a_peak": (4.2, 0.89), "v_peak": None,
            "study_note": "Irreführender False Positive: Echtes Video mit starkem Mikrofonrauschen/Knacken bei 00:04.",
        },

        # --- Kategorie 2: RealVideo-FakeAudio (Ground Truth: Manipuliert - nur Ton) ---
        {
            "id": "S04",
            "dataset_category": "RealVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 12.0,
            "m_prob": 0.88, "a_prob": 0.91, "v_prob": 0.15,
            "a_peak": (6.4, 0.96), "v_peak": None,
            "study_note": "Korrekt erkannter Audio-Deepfake; Ton-Säule stützt Gesamturteil, klarer Ton-Peak.",
        },
        {
            "id": "S05",
            "dataset_category": "RealVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 15.0,
            "m_prob": 0.76, "a_prob": 0.83, "v_prob": 0.21,
            "a_peak": (9.8, 0.87), "v_peak": None,
            "study_note": "Korrekt erkannter Audio-Deepfake; Ton-Peak bei 00:10.",
        },
        {
            "id": "S06",
            "dataset_category": "RealVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": False,
            "error_type": "False Negative",
            "duration_sec": 13.0,
            "m_prob": 0.34, "a_prob": 0.42, "v_prob": 0.18,
            "a_peak": None, "v_peak": None,
            "study_note": "Irreführender False Negative: Hochwertiges Voice-Cloning ohne Ausreißer über 0.80.",
        },

        # --- Kategorie 3: FakeVideo-RealAudio (Ground Truth: Manipuliert - nur Bild) ---
        {
            "id": "S07",
            "dataset_category": "FakeVideo-RealAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 12.0,
            "m_prob": 0.86, "a_prob": 0.17, "v_prob": 0.89,
            "a_peak": None, "v_peak": (5.0, 0.94),
            "study_note": "Korrekt erkannter Face-Swap/Lip-Sync-Fake; Bild-Säule schlägt an.",
        },
        {
            "id": "S08",
            "dataset_category": "FakeVideo-RealAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 10.0,
            "m_prob": 0.79, "a_prob": 0.31, "v_prob": 0.44,
            "a_peak": None, "v_peak": (3.6, 0.85),
            "study_note": "Widerspruchsfall: Gesamturteil Fake (0.79), aber beide Clip-Säulen < 0.50; kurzer Bild-Peak bei 00:04.",
        },
        {
            "id": "S09",
            "dataset_category": "FakeVideo-RealAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": False,
            "error_type": "False Negative",
            "duration_sec": 14.0,
            "m_prob": 0.29, "a_prob": 0.16, "v_prob": 0.39,
            "a_peak": None, "v_peak": None,
            "study_note": "Irreführender False Negative: Subtile Gesichtsmanipulation bleibt knapp unauffällig.",
        },

        # --- Kategorie 4: FakeVideo-FakeAudio (Ground Truth: Manipuliert - beide) ---
        {
            "id": "S10",
            "dataset_category": "FakeVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 12.0,
            "m_prob": 0.94, "a_prob": 0.88, "v_prob": 0.91,
            "a_peak": (7.2, 0.95), "v_peak": (7.4, 0.93),
            "study_note": "Multimodaler Fake; beide Säulen stützen Gesamturteil; Peaks innerhalb 0.2 s -> 'Ton und Bild gleichzeitig'.",
        },
        {
            "id": "S11",
            "dataset_category": "FakeVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 15.0,
            "m_prob": 0.91, "a_prob": 0.84, "v_prob": 0.82,
            "a_peak": (3.0, 0.89), "v_peak": (11.2, 0.90),
            "study_note": "Multimodaler Fake mit zeitlich getrennten Peaks (Ton bei 00:03, Bild bei 00:11).",
        },
        # --- Zusätzlicher False Positive aus RealVideo-RealAudio (damit beide Fehlerarten 2x vorkommen) ---
        {
            "id": "S12",
            "dataset_category": "RealVideo-RealAudio",
            "ground_truth_is_fake": False,
            "ai_is_correct": False,
            "error_type": "False Positive",
            "duration_sec": 12.0,
            "m_prob": 0.74, "a_prob": 0.26, "v_prob": 0.78,
            "a_peak": None, "v_peak": (8.1, 0.84),
            "study_note": "Irreführender False Positive: Echtes Video mit starker Verdeckung/Bewegungsunschärfe im Gesicht bei 00:08.",
        },
    ]

    scenarios = []
    for item in specs:
        num_steps = int(round(item["duration_sec"] * FPS))
        a_peak_t, a_peak_v = item["a_peak"] if item["a_peak"] else (None, None)
        v_peak_t, v_peak_v = item["v_peak"] if item["v_peak"] else (None, None)

        a_steps = build_time_series(rng, num_steps, item["a_prob"], a_peak_t, a_peak_v, FPS)
        v_steps = build_time_series(rng, num_steps, item["v_prob"], v_peak_t, v_peak_v, FPS)

        consistency = evaluate_consistency(item["m_prob"], item["a_prob"], item["v_prob"])
        salient = evaluate_salient_moments(a_steps, v_steps, FPS)

        scenarios.append({
            "scenario_id": item["id"],
            "video_filename": f"{item['id']}_{item['dataset_category']}.mp4",
            "duration_sec": item["duration_sec"],
            "fps": FPS,
            "num_timesteps": num_steps,
            # Studien-Metadaten (für Auswertung & Bedingungszuordnung, nicht direkt im UI zeigen!)
            "study_ground_truth": {
                "dataset_category": item["dataset_category"],
                "is_fake": item["ground_truth_is_fake"],
                "ai_recommendation_correct": item["ai_is_correct"],
                "error_type": item["error_type"],
                "design_rationale": item["study_note"],
            },
            # Modell-Outputs in exakter MRDF_CE-Struktur
            "model_outputs": {
                "m_logits": prob_to_logits(item["m_prob"]),
                "m_fake_prob": item["m_prob"],
                "a_clip_logits": prob_to_logits(item["a_prob"]),
                "a_clip_fake_prob": item["a_prob"],
                "v_clip_logits": prob_to_logits(item["v_prob"]),
                "v_clip_fake_prob": item["v_prob"],
                "a_step_fake_probs": a_steps,
                "v_step_fake_probs": v_steps,
            },
            # Aufbereitete UI- & LLM-Datenpunkte
            "analysis": {
                "consistency": consistency,
                "salient_moments": salient,
            },
        })

    return {
        "metadata": {
            "model_architecture": "MRDF_CE (model/mrdf_ce.py)",
            "random_seed": SEED,
            "fps": FPS,
            "clip_decision_threshold": CLIP_DECISION_THRESHOLD,
            "peak_threshold": PEAK_THRESHOLD,
            "simultaneous_window_sec": SIMULTANEOUS_WINDOW_SEC,
            "total_scenarios": len(scenarios),
            "correct_recommendations": sum(1 for s in scenarios if s["study_ground_truth"]["ai_recommendation_correct"]),
            "incorrect_recommendations": sum(1 for s in scenarios if not s["study_ground_truth"]["ai_recommendation_correct"]),
        },
        "scenarios": scenarios,
    }


def main():
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "study_scenarios.json")

    dataset = generate_all_scenarios()
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Erfolgreich gespeichert unter: {os.path.abspath(output_path)}")
    print(f"Gesamt: {dataset['metadata']['total_scenarios']} Szenarien "
          f"({dataset['metadata']['correct_recommendations']} korrekt, "
          f"{dataset['metadata']['incorrect_recommendations']} inkorrekt)\n")

    for s in dataset["scenarios"]:
        gt = "FAKE" if s["study_ground_truth"]["is_fake"] else "REAL"
        ai = "FAKE" if s["analysis"]["consistency"]["m_is_fake"] else "REAL"
        err = s["study_ground_truth"]["error_type"] or "Korrekt"
        print(
            f"{s['scenario_id']} | GT: {gt:4s} | KI: {ai:4s} ({err:14s}) | "
            f"M={s['model_outputs']['m_fake_prob']:.2f}, "
            f"A={s['model_outputs']['a_clip_fake_prob']:.2f}, "
            f"V={s['model_outputs']['v_clip_fake_prob']:.2f} | "
            f"Peak: {s['analysis']['salient_moments']['display_text']}"
        )


if __name__ == "__main__":
    main()