# PhysioAI — Team KinetiQ

**Innodata AI Catalyst ’26 | University Track | Healthcare | University of Peradeniya**

PhysioAI is a webcam-first, multi-agent rehabilitation decision-support research prototype. It helps patients perform clinician-prescribed upper-limb exercises at home or in rural healthcare settings, records movement measurements, and supports remote physiotherapist review. It is not a diagnostic system or a substitute for a clinician.

## Features

- Elbow flexion and basic shoulder abduction monitoring using MediaPipe Pose and OpenCV.
- LightGBM-based joint-angle correction with calibration fallback; visibility filtering, repetition counting, range of motion (ROM), duration and posture flags.
- Patient and clinician React dashboards, prescription management, session history and live monitoring.
- FastAPI backend, SQLAlchemy persistence, authenticated routes and offline synchronization components.
- n8n assessment, progress, coaching and safety workflows with structured JSON outputs and agent traces.

The repository contains the vision, web and agent components; a complete integrated deployment, final clinical review flow and comparative benchmark still require verification. See [project details](docs/PROJECT_DETAILS.md) for status and limitations.

## Architecture

```mermaid
flowchart LR
    C[Webcam] --> V[Pose and angle pipeline]
    V --> R[Rep counting and assessment]
    R --> API[FastAPI]
    API --> DB[(Session history)]
    API -. integration to verify .-> N[n8n orchestration]
    N --> A[Assessment]
    A --> P[Progress]
    P --> S[Coaching and safety]
    S -. return path to verify .-> API
    API --> UI[React dashboard]
    UI --> H[Physiotherapist review]
```

## Repository structure

```text
Kinetiq-peradeniya/
├── README.md
├── project/
│   ├── main.py                  # Backend launcher
│   ├── requirements.txt
│   ├── demo_cv.py               # Local webcam demo
│   ├── config.yaml
│   ├── agents/                  # n8n exports, fixtures, contracts
│   ├── backend/                 # API, models, AI runtime, migrations
│   ├── dashboard/               # React/Vite frontend
│   ├── assessment/              # Rules, DTW and scoring
│   ├── capture/, pose/, vision/ # Vision pipeline components
│   ├── network/, deploy/        # Networking and deployment
│   ├── data/, templates/        # Model assets and templates
│   ├── scripts/, tests/         # Setup, research and tests
│   └── traning notebooks/       # Training/validation notebooks
├── docs/
│   ├── Proposal.docx
│   ├── Workflow.md
│   └── PROJECT_DETAILS.md
└── project-demo.mp4             # Add final demonstration before submission
```

## Getting started

Prerequisites: Python 3.11 recommended (MediaPipe 0.10.14 supports Python 3.10–3.12), a webcam, Node.js/npm for the web UI, and Docker Compose for n8n. Use fictional patient data only. Ensure model/data assets are permitted for the competition and distribution before using them.

```bash
git clone https://github.com/suvini2001/Kinetiq-peradeniya.git
cd Kinetiq-peradeniya/project
python -m venv .venv
```

Activate the environment: Windows PowerShell `.\.venv\Scripts\Activate.ps1`; macOS/Linux `source .venv/bin/activate`.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

### 1. Local camera demonstration

For elbow flexion, stand side-on to the camera with the measured arm nearest the lens, camera approximately shoulder height. For shoulder abduction, face the camera with both shoulders and hips visible and raise the arm sideways. Keep the camera stable and use good lighting.

```bash
python capture/calibrate_ui.py --side right
python demo_cv.py --exercise elbow --side right
python demo_cv.py --exercise shoulder --side right
```

The local demo enters readiness, calibration and counting phases. Press `q` to end. Session logs remain local. The shoulder fallback requires `data/population_curve_shoulder_front.json`; transfer this from the original repository if absent.

### 2. Web prototype

The backend requires local database and authentication configuration; do not commit secrets. For the basic backend, after configuring your local environment, run from `project/`:

```bash
python main.py
```

In another terminal:

```bash
cd project/dashboard
npm ci
npm run dev
```

Open the URL shown by Vite (normally `http://localhost:5173`). The backend default is `http://127.0.0.1:8000` (API docs `/docs`). The basic launcher does not automatically start real AI inference, the dashboard or n8n.

### 3. Isolated real-AI browser demo (macOS/Linux reference path)

The existing scripts use POSIX virtual-environment paths, and the AI lockfile was tested on Apple Silicon. Windows users must adapt `.venv-ai/bin/python` and `.venv-web/bin/python` to `Scripts/python.exe` and verify dependency compatibility; do not assume this launcher works unchanged.

From `project/`:

```bash
python3.11 -m venv .venv-web
.venv-web/bin/python -m pip install -r backend/requirements-web.txt
python3.11 scripts/setup_web_ai.py --python "$(command -v python3.11)"
.venv-web/bin/python scripts/run_web_ai.py --check
(cd dashboard && npm ci)
.venv-web/bin/python scripts/start_ai_demo.py
```

The isolated demo is designed to create a separate SQLite database with fictional records and locally generated credentials. Read `.local-ai-demo/access.txt` privately. Open `http://localhost:5180` (API port 8002). Use the clinician portal to review the prescribed exercise, then sign in as the fictional patient, select **Open Real AI Session**, grant camera permission, perform the exercise and save results. The browser AI path sends frames to the configured inference backend with consent; it differs from the local webcam path. Keep a single Uvicorn worker because session state is in memory.

### 4. n8n multi-agent workflows

```bash
cd project/agents
# Copy .env.example to .env locally, remove duplicate entries and set strong values.
docker compose up -d
```

Open `http://localhost:5678`. Import workflow JSON files from `workflows/`, including `Supervisor_integrated.json` after transferring it from the original repository. Configure your own OpenRouter credential, remap imported subworkflow IDs, review webhook/host routing and test with synthetic fixtures. The integrated Supervisor has a manual test trigger; use it first before wiring it to FastAPI. Do not assume importing the exports automatically connects the application to n8n.

See [Workflow.md](docs/Workflow.md) for the exact orchestration sequence and verification requirements.

## Tests and evaluation

From `project/`, run `python -m pytest -q`. For browser tests, install dashboard dependencies and run the Playwright tests using the dashboard configuration. For agent tests, use the committed synthetic fixtures and `agents/tests/checks/output.py` after configuring the workflows. See [PROJECT_DETAILS.md](docs/PROJECT_DETAILS.md) for evaluation design and reported research results; no completed fair single-agent versus multi-agent benchmark is asserted here.

## Privacy, licensing and safety

- Use only clinician-prescribed exercises; never diagnose or change treatment automatically.
- Low-confidence measurements should prompt a retry or clinician review, not unsupported conclusions.
- Keep environment variables, session logs, database files, patient identifiers, private recordings and credentials out of Git.
- See `project/data/README.md` for asset terms. REHAB24-6 derived assets are listed under CC BY-NC 4.0; confirm permission for this competition and redistribution. Fit3D data and restricted derivatives must not be redistributed.
- This prototype is not clinically validated or production-ready.

## Documentation

- [Proposal](docs/Proposal.docx)
- [Workflow](docs/Workflow.md)
- [Project details](docs/PROJECT_DETAILS.md)

**Team KinetiQ — University of Peradeniya**
