Voltra ⚡
FieldSurge — Intelligent sizing & diagnostics for junior electricians in the field
Who we’re designing for
Junior electricians and electrical helpers (often freshers or informally trained workers) in Northeast India, including cities like Guwahati. Their days involve physical labor — climbing, working in confined spaces or at heights, handling live wires in extreme heat, humidity, rain, and dusty sites — usually under tight deadlines with limited formal training or immediate mentor support.
The specific problem they face
On-site, they frequently have to make quick decisions on fuse/breaker sizing, wire gauge selection, or fault diagnosis using only rough measurements and rule-of-thumb knowledge. Real-world variables (long cable runs, high ambient temperature, poor power factor, installation conditions) make mental calculations unreliable. Wrong choices lead to overloads, excessive voltage drop, power loss, equipment damage, costly callbacks, or — worst case — electrical shocks and fires. Fault finding often relies on guesswork from multimeter readings.
What slows them down: trial-and-error under pressure, fear of mistakes, and lack of quick, reliable decision support that works with noisy/incomplete data on a phone at the job site.
Why this problem matters (and isn’t solved well)
Electrical accidents and rework due to sizing/fault errors are unfortunately common in India because of training gaps and tools that assume ideal lab-like conditions. Existing solutions like LTspice, KiCad, or basic online calculators require clean inputs, schematics, or desktop access — none of which fit the messy reality of field work. Voltra is built specifically for what they actually have in hand.
How Voltra helps in their day-to-day life
A junior electrician on a hot afternoon job can open Voltra on their phone, enter basic load details or multimeter readings, and instantly get:

Physics-accurate recommendation for breaker or wire size
Utilization %, voltage drop, power loss, and safety assessment
FieldSurge ML prediction with honest confidence interval (it widens when inputs are noisy or unusual)
Clear guidance on whether it’s safe to proceed

This reduces guesswork, prevents dangerous or costly mistakes, saves time on re-work, builds their confidence/skills over time, and lets them focus on the physical work instead of mental math under stress.

## What it does
 
Three modules, three real problems:
 
**Fuse / Breaker Sizing** — given load wattage, voltage, and power factor, returns the correct IEC 60898 breaker rating with utilization percentage and safety assessment.
 
**Wire / Cable Sizing** — given load, cable run length, installation type, and ambient temperature, returns the minimum IEC 60228 cross-section that satisfies both current capacity and voltage drop limits.
 
**Fault Diagnosis** — guided multimeter walkthrough. Enter supply status, load voltage, continuity, resistance, and visual observations. Returns a ranked list of fault hypotheses (open circuit, short circuit, ground fault, overload, high-resistance joint) with probability scores.
 
Every result includes a physics-ground-truth answer alongside a **FieldSurge ML prediction** — an XGBoost surrogate with Gaussian Process uncertainty quantification that tells you how confident the model is in that specific input region.
 
---
 
## How FieldSurge works
 
FieldSurge is not an LLM. It is a purpose-built ML model with a real physics backbone.
 
A Python physics engine generates synthetic training data using Ohm's law, Kirchhoff's laws, IEC thermal derating curves, and voltage drop formulas. XGBoost trains on this data as a fast surrogate. A Gaussian Process runs alongside it — when inputs are unusual or measurements are noisy, the confidence interval widens rather than pretending certainty that isn't there.
 
The result is an answer that knows what it doesn't know.
 
---
 
## Stack
 
| Layer | Technology |
|---|---|
| Physics engine | Python / NumPy |
| ML model | XGBoost + Gaussian Process (scikit-learn) |
| Backend | FastAPI + Uvicorn |
| Frontend | HTML / CSS / Vanilla JS |
 
---
 
## Getting started
 
### 1. Install dependencies
 
```bash
cd backend
pip install -r requirements.txt
```
 
### 2. Train the models
 
Run this once. Generates synthetic training data and saves three model files to `backend/models/`.
 
```bash
cd backend
python train.py
```
 
Expected output:
```
========================================
VOLTRA TRAINING SUMMARY
========================================
Scenario: fuse   | Samples: 1857 | Best Score: 100.00
Scenario: wire   | Samples: 1816 | Best Score: 99.40
Scenario: fault  | Samples: 2000 | Best Score: 67.90
========================================
```
 
### 3. Launch
 
From the project root:
 
```bash
python start.py
```
 
This starts the FastAPI backend on `http://localhost:8000` and opens the frontend in your default browser automatically. One command, everything runs.
 
To stop: `Ctrl+C`
 
---
 
## API
 
| Route | Method | Description |
|---|---|---|
| `/health` | GET | Backend status check |
| `/size/fuse` | POST | Breaker sizing |
| `/size/wire` | POST | Wire sizing |
| `/diagnose/fault` | POST | Fault diagnosis |
 
Every POST route returns both the physics result and the FieldSurge ML prediction in a flat JSON response including `ml_score`, `ml_uncertainty`, `confidence_low`, and `confidence_high`.
 
---
 
## Project structure
 
```
Voltra/
├── start.py                  # Single launcher — runs backend + opens frontend
├── README.md
├── backend/
│   ├── physics_engine.py     # IEC-standard physics for all three scenarios
│   ├── field_surge.py        # FieldSurge ML engine (XGBoost + GP)
│   ├── train.py              # Generates data + trains models
│   ├── main.py               # FastAPI routes
│   ├── models/               # Trained .pkl files (generated by train.py)
│   └── requirements.txt
└── Frontend/
    ├── index.html
    ├── style.css
    └── scripts.js
```
 
---
 
*Built at Grizzly Hacks III — April 2026*
 