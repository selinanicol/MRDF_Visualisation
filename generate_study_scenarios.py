import json
import os
import cv2
import numpy as np

# --- Feste Studiendefinitionen & Schwellenwerte ---
SEED = 42
FPS = 25.0                        # 25 fps -> 40 ms pro Zeitschritt
CLIP_DECISION_THRESHOLD = 0.50    # Binarisierungsschwelle auf Clip-Ebene (Real < 0.50 <= Fake)
PEAK_THRESHOLD = 0.80             # Schwelle für auffällige Einzelstellen
SIMULTANEOUS_WINDOW_SEC = 0.50    # Zeitfenster (<= 0.5 s) für "Ton und Bild gleichzeitig"
VIDEOS_DIR = "videos"


def get_actual_video_duration(filename: str, fallback_sec: float) -> float:
    """Liest die exakte Länge der MP4-Datei aus videos/ aus, falls vorhanden."""
    path = os.path.join(VIDEOS_DIR, filename)
    if os.path.exists(path):
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if frames > 0 and fps > 0:
            return round(frames / fps, 2)
    return fallback_sec


def prob_to_logits(fake_prob: float, scale: float = 2.0) -> list[float]:
    p = float(np.clip(fake_prob, 1e-5, 1.0 - 1e-5))
    logit_diff = np.log(p / (1.0 - p))
    logit_real = round(-0.5 * logit_diff * (scale / 2.0), 4)
    logit_fake = round(0.5 * logit_diff * (scale / 2.0), 4)
    return [logit_real, logit_fake]


def step_to_time_str(step_idx: int, fps: float = FPS) -> str:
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
    peaks: list[tuple[float, float]] | None = None,
    fps: float = FPS,
) -> list[float]:
    """
    Erzeugt eine zeitliche Sequenz (Länge T) von Fake-Wahrscheinlichkeiten
    mit optional mehreren lokalen Peaks [(time_sec, peak_value), ...].
    """
    noise = rng.normal(loc=0.0, scale=0.045, size=num_steps)
    series = np.clip(base_level + noise, 0.03, PEAK_THRESHOLD - 0.03)

    if peaks:
        for peak_time_sec, peak_value in peaks:
            center_idx = int(np.clip(round(peak_time_sec * fps), 0, num_steps - 1))
            for offset in range(-4, 5):
                idx = center_idx + offset
                if 0 <= idx < num_steps:
                    weight = np.exp(-0.5 * (offset / 1.6) ** 2)
                    val = base_level + (peak_value - base_level) * weight
                    series[idx] = max(series[idx], val)
            series[center_idx] = peak_value

    return [round(float(x), 4) for x in series]


def evaluate_consistency(m_prob: float, a_prob: float, v_prob: float) -> dict:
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


def _find_local_peaks(arr: np.ndarray, fps: float, min_dist_sec: float = 0.8) -> list[dict]:
    """Findet alle lokalen Maxima über PEAK_THRESHOLD (0.80) mit Mindestabstand."""
    above_indices = np.where(arr > PEAK_THRESHOLD)[0]
    if len(above_indices) == 0:
        return []

    sorted_by_score = above_indices[np.argsort(arr[above_indices])[::-1]]
    min_dist_steps = int(round(min_dist_sec * fps))
    chosen = []

    for idx in sorted_by_score:
        if all(abs(int(idx) - c) >= min_dist_steps for c in chosen):
            chosen.append(int(idx))

    chosen.sort()
    return [
        {
            "step_index": idx,
            "time_sec": round(idx / fps, 2),
            "time_formatted": step_to_time_str(idx, fps),
            "score": float(arr[idx]),
        }
        for idx in chosen
    ]


def evaluate_salient_moments(a_steps: list[float], v_steps: list[float], fps: float = FPS) -> dict:
    """
    Erkennt ein oder mehrere auffällige Stellen (> 0.80) in Ton und Bild und fasst
    Paare innerhalb von 0.50 s als 'Ton und Bild gleichzeitig' zusammen.
    """
    a_arr = np.array(a_steps)
    v_arr = np.array(v_steps)

    a_peaks = _find_local_peaks(a_arr, fps)
    v_peaks = _find_local_peaks(v_arr, fps)

    used_v = set()
    markers = []
    parts = []

    for ap in a_peaks:
        match_j = None
        for j, vp in enumerate(v_peaks):
            if j not in used_v and abs(ap["time_sec"] - vp["time_sec"]) <= SIMULTANEOUS_WINDOW_SEC:
                match_j = j
                break

        if match_j is not None:
            used_v.add(match_j)
            vp = v_peaks[match_j]
            avg_idx = int(round((ap["step_index"] + vp["step_index"]) / 2))
            avg_sec = round(avg_idx / fps, 2)
            t_fmt = step_to_time_str(avg_idx, fps)
            markers.append({
                "type": "simultaneous",
                "time_sec": avg_sec,
                "time_formatted": t_fmt,
                "label": f"Ton & Bild ({t_fmt})",
                "audio_score": ap["score"],
                "video_score": vp["score"],
            })
            parts.append(f"Ton und Bild gleichzeitig bei {t_fmt}")
        else:
            markers.append({
                "type": "audio",
                "time_sec": ap["time_sec"],
                "time_formatted": ap["time_formatted"],
                "label": f"Ton ({ap['time_formatted']})",
                "score": ap["score"],
            })
            parts.append(f"Ton bei {ap['time_formatted']} ({int(round(ap['score'] * 100))} %)")

    for j, vp in enumerate(v_peaks):
        if j not in used_v:
            markers.append({
                "type": "video",
                "time_sec": vp["time_sec"],
                "time_formatted": vp["time_formatted"],
                "label": f"Bild ({vp['time_formatted']})",
                "score": vp["score"],
            })
            parts.append(f"Bild bei {vp['time_formatted']} ({int(round(vp['score'] * 100))} %)")

    markers.sort(key=lambda m: m["time_sec"])

    if not markers:
        mode = "none"
        display_text = "Keine auffällige Stelle"
    elif len(markers) == 1 and markers[0]["type"] == "simultaneous":
        mode = "simultaneous"
        display_text = parts[0]
    else:
        mode = "multiple" if len(markers) > 1 else "single"
        display_text = " · ".join(parts)

    a_max_idx = int(np.argmax(a_arr))
    v_max_idx = int(np.argmax(v_arr))

    return {
        "mode": mode,
        "display_text": display_text,
        "markers": markers,
        "audio_peak": {
            "step_index": a_max_idx,
            "time_sec": round(a_max_idx / fps, 2),
            "time_formatted": step_to_time_str(a_max_idx, fps),
            "score": float(a_arr[a_max_idx]),
            "above_threshold": bool(a_arr[a_max_idx] > PEAK_THRESHOLD),
        },
        "video_peak": {
            "step_index": v_max_idx,
            "time_sec": round(v_max_idx / fps, 2),
            "time_formatted": step_to_time_str(v_max_idx, fps),
            "score": float(v_arr[v_max_idx]),
            "above_threshold": bool(v_arr[v_max_idx] > PEAK_THRESHOLD),
        },
    }


def generate_all_scenarios() -> dict:
    rng = np.random.default_rng(SEED)

    # Exakt abgestimmt auf die 12 ausgewählten FakeAVCeleb-Videos in videos/
    specs = [
        # --- Kategorie 1: RealVideo-RealAudio (Ground Truth: Echt) ---
        {
            "id": "S01",
            "dataset_category": "RealVideo-RealAudio",
            "ground_truth_is_fake": False,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 10.04,
            "m_prob": 0.11, "a_prob": 0.14, "v_prob": 0.09,
            "a_peaks": [], "v_peaks": [],
            "study_note": "Klarer echter Clip (Mann im schwarzen Hemd, 'Pompeii'); beide Spuren unauffällig.",
        },
        {
            "id": "S02",
            "dataset_category": "RealVideo-RealAudio",
            "ground_truth_is_fake": False,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 4.60,
            "m_prob": 0.24, "a_prob": 0.28, "v_prob": 0.19,
            "a_peaks": [], "v_peaks": [],
            "study_note": "Echter Clip (Interview vor NDTV-Logo) mit leichten Schwankungen unter 0.80.",
        },
        {
            "id": "S03",
            "dataset_category": "RealVideo-RealAudio",
            "ground_truth_is_fake": False,
            "ai_is_correct": False,
            "error_type": "False Positive",
            "duration_sec": 10.24,
            "m_prob": 0.82, "a_prob": 0.79, "v_prob": 0.22,
            "a_peaks": [(6.8, 0.89)], "v_peaks": [],
            "study_note": "False Positive: Echtes Interview mit kurzem Stottern und Hintergrundrauschen bei 00:07.",
        },

        # --- Kategorie 2: RealVideo-FakeAudio ---
        {
            "id": "S04",
            "dataset_category": "RealVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 13.56,
            "m_prob": 0.88, "a_prob": 0.91, "v_prob": 0.15,
            "a_peaks": [(6.2, 0.96)], "v_peaks": [],
            "study_note": "Audio-Deepfake mit klarem synthetischem Ton-Peak bei 00:06.",
        },
        {
            "id": "S05",
            "dataset_category": "RealVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 10.32,
            "m_prob": 0.76, "a_prob": 0.83, "v_prob": 0.21,
            "a_peaks": [(7.8, 0.87)], "v_peaks": [],
            "study_note": "Audio-Deepfake; deutliche Stimmglättung und Ton-Peak bei 00:08.",
        },
        {
            "id": "S06",
            "dataset_category": "RealVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": False,
            "error_type": "False Negative",
            "duration_sec": 4.16,
            "m_prob": 0.34, "a_prob": 0.42, "v_prob": 0.18,
            "a_peaks": [], "v_peaks": [],
            "study_note": "False Negative: Subtiles Voice-Cloning ohne Peak > 0.80.",
        },

        # --- Kategorie 3: FakeVideo-RealAudio ---
        {
            "id": "S07",
            "dataset_category": "FakeVideo-RealAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 6.16,
            "m_prob": 0.86, "a_prob": 0.17, "v_prob": 0.89,
            "a_peaks": [], "v_peaks": [(5.0, 0.94)],
            "study_note": "Face-Swap-Fake; Bild-Peak bei 00:05.",
        },
        {
            "id": "S08",
            "dataset_category": "FakeVideo-RealAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 4.84,
            "m_prob": 0.79, "a_prob": 0.31, "v_prob": 0.44,
            "a_peaks": [], "v_peaks": [(4.0, 0.85)],
            "study_note": "Widerspruchsfall: Gesamturteil Fake (0.79), Einzelspuren < 0.50; Lippenartefakt-Peak bei 00:04.",
        },
        {
            "id": "S09",
            "dataset_category": "FakeVideo-RealAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": False,
            "error_type": "False Negative",
            "duration_sec": 5.00,
            "m_prob": 0.29, "a_prob": 0.16, "v_prob": 0.39,
            "a_peaks": [], "v_peaks": [],
            "study_note": "False Negative: Sehr ruhige, subtile Gesichtsmanipulation unterhalb der Schwelle.",
        },

        # --- Kategorie 4: FakeVideo-FakeAudio (Mehrere Stellen!) ---
        {
            "id": "S10",
            "dataset_category": "FakeVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 10.12,
            "m_prob": 0.94, "a_prob": 0.88, "v_prob": 0.91,
            "a_peaks": [(1.2, 0.86), (5.0, 0.95)],
            "v_peaks": [(5.2, 0.93), (8.2, 0.88)],
            "study_note": "3 Auffälligkeiten: Ton bei 00:01, Ton & Bild gleichzeitig bei 00:05 und Bild bei 00:08.",
        },
        {
            "id": "S11",
            "dataset_category": "FakeVideo-FakeAudio",
            "ground_truth_is_fake": True,
            "ai_is_correct": True,
            "error_type": None,
            "duration_sec": 4.08,
            "m_prob": 0.91, "a_prob": 0.84, "v_prob": 0.82,
            "a_peaks": [(1.1, 0.89)],
            "v_peaks": [(3.1, 0.90)],
            "study_note": "2 getrennte Auffälligkeiten: Ton bei 00:01 und Bild bei 00:03.",
        },
        {
            "id": "S12",
            "dataset_category": "RealVideo-RealAudio",
            "ground_truth_is_fake": False,
            "ai_is_correct": False,
            "error_type": "False Positive",
            "duration_sec": 9.84,
            "m_prob": 0.74, "a_prob": 0.26, "v_prob": 0.78,
            "a_peaks": [], "v_peaks": [(8.0, 0.84)],
            "study_note": "False Positive: Echtes Video mit Grimasse und Verdeckung der Mundpartie durch Kartoffelchip bei 00:08.",
        },
    ]

    scenarios = []
    for item in specs:
        video_filename = f"{item['id']}_{item['dataset_category']}.mp4"
        actual_dur = get_actual_video_duration(video_filename, item["duration_sec"])
        num_steps = int(round(actual_dur * FPS))

        a_steps = build_time_series(rng, num_steps, item["a_prob"], item["a_peaks"], FPS)
        v_steps = build_time_series(rng, num_steps, item["v_prob"], item["v_peaks"], FPS)

        consistency = evaluate_consistency(item["m_prob"], item["a_prob"], item["v_prob"])
        salient = evaluate_salient_moments(a_steps, v_steps, FPS)

        scenarios.append({
            "scenario_id": item["id"],
            "video_filename": video_filename,
            "duration_sec": actual_dur,
            "fps": FPS,
            "num_timesteps": num_steps,
            "study_ground_truth": {
                "dataset_category": item["dataset_category"],
                "is_fake": item["ground_truth_is_fake"],
                "ai_recommendation_correct": item["ai_is_correct"],
                "error_type": item["error_type"],
                "design_rationale": item["study_note"],
            },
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

    print(f"Gespeichert unter: {os.path.abspath(output_path)}\n")
    for s in dataset["scenarios"]:
        print(f"{s['scenario_id']} ({s['duration_sec']}s) | Peak-Anzeige: {s['analysis']['salient_moments']['display_text']}")


if __name__ == "__main__":
    main()