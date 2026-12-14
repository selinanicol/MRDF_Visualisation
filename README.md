# MRDF // Multimodal Authenticity Visualisation & Explainable AI

Eine interaktive Web-Anwendung zur Evaluation hilfreicher Visualisierungen und KI-Erklärungen für multimodale Deepfake-Detektoren (basierend auf der **MRDF-Architektur**: https://github.com/Vincent-ZHQ/MRDF).

Die Plattform kombiniert eine 25-fps-Echtzeit-Telemetrie für Audio- und Videospuren mit einem 4-stufigen KI-Erklärassistenten (Claude API mit automatischem Regel-Fallback), echten *FakeAVCeleb*-Videostimuli sowie einer integrierten Studien-Datenerfassung für Nutzertests.

---

## Funktionsübersicht

- **Echtzeit-Telemetrie (25 fps):** Während der Videowiedergabe starten die Balken für Audio und Video bei `0 %` und synchronisieren sich framegenau mit den Modell-Wahrscheinlichkeiten (`a_step_fake_probs`, `v_step_fake_probs`).
- **Unvoreingenommene Erstansicht (Anti-Spoiler):** Gesamturteil (`m_logits`), Konsistenzprüfung zwischen Einzelspuren und Gesamturteil sowie auffällige Zeitmarken (`> 80 %` Schwelle) werden erst nach vollständigem Videodurchlauf freigeschaltet.
- **Zeitmarken & Direkt-Sprung:** Auffällige Stellen über `80 %` werden auf der Zeitleiste markiert und über direkte Jump-Buttons ansteuerbar gemacht (inkl. automatischer Zusammenfassung gleichzeitiger Audio-/Video-Peaks innerhalb von `0,5 s` via Non-Maximum Suppression).
- **4-Stufen-KI-Erklärassistent:** Nach Videoende (oder auf Klick) liefert der Chat eine prägnante Einordnung entlang von 4 Stufen (*Befund & Konsistenz*, *Zeitmarken*, *neutrale Beobachtungstipps*, *Datenbasis & Modellgrenzen*) ohne Halluzination technischer Artefakte. Rückfragen sind direkt im Chat möglich.
- **Studien-Modus & Logging:** Unterstützt zwei Versuchsbedingungen (`MODE A: Telemetry + AI Chat` vs. `MODE B: Telemetry Only`), deterministische Randomisierung (`Seed 42`), eigene Video-Uploads (CPU-Inferenz via `run_mrdf_ce_cpu.py`) und automatisches Logging aller Entscheidungen (inkl. Reaktionszeit, Confidence-Rating und Interaktionen).

---

## Projektstruktur

```text
.
├── app.py                        # FastAPI-Backend, Claude-Integration & Studien-API
├── generate_study_scenarios.py   # Generator für die 12 kalibrierten Studien-Szenarien (S01–S12)
├── run_mrdf_ce_cpu.py            # CPU-Inferenz & Artefakt-Extraktion für MRDF_CE (Python 3.14)
├── static/
│   └── index.html                # Frontend (Tailwind CSS, Echtzeit-Player/Canvas & Chat-UI)
├── data/
│   ├── FakeAVCeleb_v1.2/         # Rohdatensatz (nichtkommerzielle Forschung, CC BY 4.0)
│   └── study_scenarios.json      # Generierte Szenario-Daten (wird durch Skript erzeugt)
├── logs/
│   └── study_responses.jsonl     # Gespeicherte Teilnehmer-Bewertungen (wird bei Nutzung erzeugt)
└── videos/
    ├── S01_RealVideo-RealAudio.mp4 ... S12_RealVideo-RealAudio.mp4  # 12 ausgewählte FakeAVCeleb-Clips (H.264)
    ├── backup_orig/              # Sicherung der unkonvertierten Originalclips
    └── uploads/                  # Speicher für hochgeladene eigene Videos

## Voraussetzungen

- Python 3.10+ (empfohlen: Python 3.11 – 3.14)
- Optional: Ein Anthropic API-Key (ANTHROPIC_API_KEY) für dynamische Chat-Antworten über Claude. Hinweis: Ohne API-Key funktioniert die Anwendung vollständig weiter, da automatisch ein strukturierter Regel-Fallback greift.

## Installation & Einrichtung

Windows (PowerShell)

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS

```
python3 -m venv .venv
source .venv/bin/activate
```

Abhängigkeiten installieren

```
pip install -r requirements.txt
```

Studiendaten generieren

```
python generate_study_scenarios.py
```

Anwendung starten

```
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```
Anschließend im Browser unter http://127.0.0.1:8000 öffnen.

## Optionale Erweiterung

**Videos**

Die 12 Szenarien (S01–S12) greifen automatisch auf die hinterlegten MP4-Dateien im Ordner videos/ zu (falls eine Datei fehlt, schaltet das Frontend automatisch auf einen 25-fps-Simulations-Canvas um):

- S01_RealVideo-RealAudio.mp4 – Echt (Unauffällig)

- S02_RealVideo-RealAudio.mp4 – Echt (Unauffällig)

- S03_RealVideo-RealAudio.mp4 – False Positive (Ton-Peak bei 00:07)

- S04_RealVideo-FakeAudio.mp4 – Audio-Fake (Ton-Peak bei 00:06)

- S05_RealVideo-FakeAudio.mp4 – Audio-Fake (Ton-Peak bei 00:08)

- S06_RealVideo-FakeAudio.mp4 – False Negative (Subtiles Voice-Cloning)

- S07_FakeVideo-RealAudio.mp4 – Video-Fake (Bild-Peak bei 00:05)

- S08_FakeVideo-RealAudio.mp4 – Video-Fake (Widerspruchsfall, Bild-Peak bei 00:04)

- S09_FakeVideo-RealAudio.mp4 – False Negative (Subtile Gesichtsmanipulation)

- S10_FakeVideo-FakeAudio.mp4 – Audio- & Video-Fake (3 Peaks: 00:01, 00:05 gleichzeitig, 00:08)

- S11_FakeVideo-FakeAudio.mp4 – Audio- & Video-Fake (2 Peaks: 00:01 Ton, 00:03 Bild)

- S12_RealVideo-RealAudio.mp4 – False Positive (Bild-Peak bei 00:08 durch Verdeckung/Grimasse)

## Studien-Auswertung

Alle abgegebenen Bewertungen über den Bereich (Studien-Frage) werden fortlaufend im JSON-Lines-Format unter data/study_responses.jsonl gespeichert. Jeder Eintrag enthält:

- `participant_id` & `condition` (`with_llm` oder `visual_only`)

- `scenario_id` & `order_index`

- `user_judgment_is_fake` (true / false) & `confidence_rating` (1–5)

- `used_llm` & `clicked_peak_marker` (Interaktions-Tracking)

- `decision_time_sec` (Bearbeitungsdauer pro Clip in Sekunden)
