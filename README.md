# MRDF // Multimodal Authenticity Visualisation & Explainable AI

Eine interaktive Web-Anwendung zur Evaluation hilfreicher Visualisierungen und KI-Erklärungen für multimodale Deepfake-Detektoren (basierend auf der **MRDF**-Architektur: [https://github.com/Vincent-ZHQ/MRDF](https://github.com/Vincent-ZHQ/MRDF)).

Die Plattform kombiniert eine **25-fps-Echtzeit-Telemetrie** für Audio- und Videospuren mit einem **4-stufigen KI-Erklärassistenten** (Claude API mit automatischem Regel-Fallback) sowie einer integrierten **Studien-Datenerfassung** für Nutzertests.

---

## Funktionsübersicht

- **Echtzeit-Telemetrie (25 fps):** Während der Videowiedergabe starten die Balken für **Audio** und **Video** bei `0 %` und synchronisieren sich framegenau mit den Modell-Wahrscheinlichkeiten.
- **Unvoreingenommene Erstansicht:** Gesamturteil (`m_logits`), Konsistenzprüfung zwischen Einzelspuren und Gesamturteil sowie auffällige Zeitmarken (`> 80 %` Schwelle) werden erst nach vollständigem Videodurchlauf freigeschaltet.
- **Zeitmarken & Direkt-Sprung:** Auffällige Stellen über `80 %` werden auf der Zeitleiste markiert und über direkte Jump-Buttons ansteuerbar gemacht (inkl. automatischer Zusammenfassung gleichzeitiger Audio-/Video-Peaks innerhalb von `0,5 s`).
- **4-Stufen-KI-Erklärassistent:** Nach Videoende (oder auf Klick) liefert der Chat eine prägnante Einordnung entlang von 4 Stufen (Befund & Konsistenz, Zeitmarken, neutrale Beobachtungstipps, Datenbasis & Modellgrenzen) ohne Halluzination technischer Artefakte. Rückfragen sind direkt im Chat möglich.
- **Studien-Modus & Logging:** Unterstützt zwei Versuchsbedingungen (`MODE A: Telemetry + AI Chat` vs. `MODE B: Telemetry Only`), deterministische Randomisierung (`Seed 42`), eigene Video-Uploads und automatisches Logging aller Entscheidungen (inkl. Reaktionszeit, Confidence-Rating und Interaktionen).

---

## Projektstruktur

```text
.
├── app.py                        # FastAPI-Backend, Claude-Integration & Studien-API
├── generate_study_scenarios.py   # Generator für die 12 kalibrierten Studien-Szenarien (S01–S12)
├── static/
│   └── index.html                # Frontend (Tailwind CSS, Echtzeit-Canvas/Player & Chat-UI)
├── data/
│   ├── study_scenarios.json      # Generierte Szenario-Daten (wird automatisch erzeugt)
│   └── study_responses.jsonl     # Gespeicherte Teilnehmer-Bewertungen (wird bei Nutzung erzeugt)
├── videos/                       # Optional: Echte MP4-Stimuli (z. B. aus FakeAVCeleb)
└── uploads/                      # Temporärer Speicher für hochgeladene eigene Videos
```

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
pip install fastapi uvicorn numpy anthropic python-multipart
```

Studiendaten generieren

```
python generate_study_scenarios.py
```

Anwendung starten

```
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

## Optionale Erweiterung

**Eigene MP4-Videos für die 12 Szenarien hinterlegen**

Standardmäßig nutzt das Frontend einen integrierten 25-fps-Simulations-Player, falls keine Videodateien vorliegen. Um echte Videoclips abzuspielen, lege die entsprechenden MP4-Dateien im Ordner videos/ nach folgendem Namensschema ab:

- S01_RealVideo-RealAudio.mp4

- S02_RealVideo-RealAudio.mp4

- ... bis S12_RealVideo-RealAudio.mp4

## Studien-Auswertung

Alle abgegebenen Bewertungen über den Bereich (Studien-Frage) werden fortlaufend im JSON-Lines-Format unter data/study_responses.jsonl gespeichert. Jeder Eintrag enthält:

- `participant_id` & `condition` (`with_llm` oder `visual_only`)

- `scenario_id` & `order_index`

- `user_judgment_is_fake` (true / false) & `confidence_rating` (1–5)

- `used_llm` & `clicked_peak_marker` (Interaktions-Tracking)

- `decision_time_sec` (Bearbeitungsdauer pro Clip in Sekunden)
