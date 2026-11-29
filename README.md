# PhysioAI — Team KinetiQ

**Innodata AI Catalyst ’26 | University Track | Healthcare | University of Peradeniya**

PhysioAI is a webcam-first, multi-agent rehabilitation decision-support prototype for patients performing clinician-prescribed upper-limb exercises at home or in rural healthcare settings. It measures movement, records session history and coordinates specialized AI agents to prepare assessment, progress and coaching insights for remote physiotherapists. A clinician reviews the guidance before it is released to the patient.

PhysioAI supports physiotherapy; it does not diagnose conditions, prescribe treatment independently or replace a qualified physiotherapist.

## Features

- **Movement monitoring:** OpenCV and MediaPipe Pose, with elbow flexion as the primary evaluated exercise and basic shoulder abduction.
- **Machine learning:** LightGBM joint-angle correction, calibration fallback, visibility checks, filtering, repetition counting, range of motion (ROM), duration and posture flags.
- **Remote review:** React/Vite patient and clinician portals, prescriptions, session history and live browser-session monitoring through authenticated HTTP polling.
- **Multi-agent analysis:** n8n coordinates Assessment, Progress, Coaching and Safety agents with structured outputs, a deterministic final safety gate and an agent trace.
- **Closed feedback loop:** FastAPI dispatches saved sessions to n8n; the callback stores insights; a clinician reviews and edits coaching before the patient receives approved feedback.
- **Offline networking:** The local desktop CV path queues measurements, retries authenticated `/api/sync` uploads and uses session UUIDs for duplicate detection. Newly stored sessions trigger the same agent pipeline. This optional path is for fictional-data testing until provenance and reliability are validated.
- **Resilience:** Bounded exponential backoff for queued uploads and three agent-dispatch attempts by default.

The main online and optional desktop synchronization paths are connected in source code. Live deployment, security configuration, networking reliability and comparative agent performance still need verification. See [Project Details](docs/PROJECT_DETAILS.md).

## Architecture

```mermaid
flowchart TD
    P[Patient follows prescription] --> C{Capture mode}
    C --> B[Browser webcam and authenticated frame API]
    C --> L[Local OpenCV webcam]
    B --> I[Server AI worker: pose, ML and assessment]
    L --> J[Local pose, ML and assessment]
    I --> F[FastAPI trusted session finish]
    J --> Q[Session packager and offline queue]
    Q --> S[Authenticated sync API - optional demo mode]
    F --> D[(Session and prescription database)]
    S --> D
    D --> E[Build event and same-patient history]
    E --> N[n8n session-completed webhook]
    N --> A[Assessment Agent]
    A --> G[Progress Agent]
    G --> K[Coaching Agent]
    K --> T[Safety Agent]
    T --> V[Deterministic Final Safety Gate]
    V --> R[FastAPI insights callback]
    R --> H[(Agent insights)]
    H --> UI[Clinician reviews and edits coaching]
    UI --> U[Approved patient feedback]
    I --> M[Clinician live view - HTTP polling]
```

Arrows represent implemented source-code paths, not independently verified deployment results. The n8n workflow is a sequential orchestrator, rather than a separate LLM Supervisor.

## Repository structure

```text
Kinetiq-peradeniya/
├── README.md
├── project/
│   ├── main.py                  # FastAPI launcher
│   ├── requirements.txt
│   ├── requirements-mlflow.txt
│   ├── demo_cv.py               # Local camera application
│   ├── session_packager.py      # Authenticated synchronization and queue
│   ├── config.yaml
│   ├── agents/                  # n8n workflows, metrics, fixtures, contracts
│   ├── backend/                 # API, AI worker, sync and agent integration
│   ├── dashboard/               # React/Vite application
│   ├── assessment/              # Rules, DTW and scoring
│   ├── capture/, pose/, vision/ # Vision pipeline components
│   ├── network/, deploy/        # Networking and deployment
│   ├── data/, templates/        # Models, calibration curves and templates
│   ├── experiments/             # E4 offline synchronization experiment
│   ├── scripts/, tests/         # Setup and verification
│   └── traning notebooks/       # Training and validation notebooks
├── docs/
│   ├── Proposal.docx
│   ├── Workflow.md
│   └── PROJECT_DETAILS.md
└── project-demo.mp4             # Required competition video; pending at audit
```

## Getting started

Prerequisites: Python 3.11 recommended (MediaPipe 0.10.14 supports Python 3.10–3.12), a webcam, Node.js/npm, Docker Compose and a Gemini API credential for the live agent workflow. Use fictional patients, a private development database and assets whose licensing permits the intended use. Never commit credentials or recordings.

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

Keep MLflow dependencies in a separate environment (`requirements-mlflow.txt`) to avoid protobuf conflicts with MediaPipe.

### 1. Local camera demonstration

For elbow flexion, stand side-on with the measured arm nearest the camera. For shoulder abduction, face the camera with shoulders and hips visible and raise the arm sideways. Keep the camera stable and use good lighting.

```bash
python capture/calibrate_ui.py --side right
python demo_cv.py --exercise elbow --side right
python demo_cv.py --exercise shoulder --side right
```

The local application runs through READY, CALIB and COUNT. Press `q` to finish. Both elbow and shoulder fallback calibration assets are included. Local measurements are saved to an ignored session JSON file; the desktop application also attempts to synchronize them through `session_packager.py`. Without configured credentials or a reachable sync API, completed uploads may be queued. Raw webcam frames are processed locally in this mode.

### 2. Web prototype

Configure local authentication and database settings before starting FastAPI. `scripts/configure_web_demo.py` can create private `.env.local` configuration for an existing PostgreSQL development database. Use only fictional records. The normal backend launcher reads `.env` (or inherited environment variables); to explicitly load `.env.local`, use Uvicorn's `--env-file` option instead.

From `project/`:

```bash
python scripts/configure_web_demo.py
python -m uvicorn main:app --app-dir backend --env-file .env.local --host 127.0.0.1 --port 8000 --workers 1
```

Alternatively, with the required variables already set in the environment, run `python main.py`. In another terminal, from the repository root:

```bash
cd project/dashboard
npm ci
npm run dev
```

Open the Vite URL (normally `http://localhost:5173`). The API is normally at `http://127.0.0.1:8000` (`/docs` for OpenAPI). The basic launcher does not start the dashboard, n8n or configure the real inference runtime automatically.

### 3. Isolated real-AI browser demo (macOS/Linux reference path)

The committed setup scripts use POSIX virtual-environment paths and the AI lockfile was tested on Apple Silicon. On Windows, adapt `.venv-ai/bin/python` and `.venv-web/bin/python` to `Scripts/python.exe`, adapt the npm subprocess invocation as needed and verify platform-compatible dependencies. These changes are not assumed to be already committed.

From `project/`:

```bash
python3.11 -m venv .venv-web
.venv-web/bin/python -m pip install -r backend/requirements-web.txt
python3.11 scripts/setup_web_ai.py --python "$(command -v python3.11)"
.venv-web/bin/python scripts/run_web_ai.py --check
(cd dashboard && npm ci)
.venv-web/bin/python scripts/start_ai_demo.py
```

The launcher creates an isolated SQLite database, fictional identities and private credentials in `.local-ai-demo/access.txt`. Open `http://localhost:5180` (API port **8002**). Sign in to the patient portal, choose **Open Real AI Session**, consent to frame transmission, perform the prescribed movement and save a calibrated session. The browser sends JPEG frames to the configured inference backend; unlike local desktop mode, raw frames cross the client/server boundary. Keep one Uvicorn worker because active inference sessions are coordinated in memory.

### 4. Connect the multi-agent pipeline

From the repository root, create `project/agents/.env` locally with strong, private `N8N_DB_PASSWORD` and `N8N_ENCRYPTION_KEY` values (use the existing database password if reusing its volume). Then start n8n:

```bash
cd project/agents
docker compose up -d
```

Open `http://localhost:5678` and import the main production-path export for this prototype:

[`PhysioTrack Integration — session-completed (real agents).json`](project/agents/workflows/PhysioTrack%20Integration%20%E2%80%94%20session-completed%20%28real%20agents%29.json)

This export contains the webhook, deterministic metrics and rule nodes, four real AI agents, structured parsers, final safety gate and HTTP callback. Configure the Gemini credentials in all four model nodes and select available model versions. At the audited commit, Assessment, Progress and Coaching use `models/gemini-3.1-flash-lite`; Safety uses `models/gemini-2.0-flash`. Verify availability in your provider account; use a fixed matched model configuration for comparative evaluation. The export is marked active, but must be imported and activated/published in the actual n8n instance. `Supervisor_integrated.json` is also included as a separate OpenRouter-based development workflow; it is not the primary live webhook path.

Set these backend variables privately before launching FastAPI (for example in `.env.local` when using the explicit env-file launch):

```dotenv
AGENTS_ENABLED=true
N8N_WEBHOOK_URL=http://localhost:5678/webhook/session-completed
AGENT_KEY=REPLACE_WITH_A_NEW_RANDOM_SECRET
AGENT_DISPATCH_ATTEMPTS=3
OFFLINE_SYNC_ENABLED=false
```

**Security setup is required before running the public export:** rotate the previously committed agent key, remove the hardcoded header value from the workflow, configure n8n Header Auth credentials using the new key for both the webhook and the outbound callback, and keep the exported JSON free of secrets. Restrict n8n's published port to local/private access. Do not reuse or disclose the old key.

Configure the final `POST insights to API` node with HTTP POST, a JSON body containing the entire final-gate output, and the matching `X-Agent-Key` credential. For n8n in Docker Desktop and a host API on port 8000, the URL expression is:

```javascript
={{ 'http://host.docker.internal:8000/api/sessions/' + $json.session_id + '/insights' }}
```

Use port **8002** if running the isolated demo. A host API bound only to loopback may not be reachable from Docker; confirm connectivity and use a private reachable interface or isolated container network with firewall restrictions. For Linux Docker, configure host-gateway networking if required. Do not expose the demo API or n8n directly to the public Internet.

The webhook currently waits for its response by default, while the backend uses a 10-second read timeout. For the asynchronous demonstration, configure the webhook to respond immediately and monitor the eventual authenticated callback separately. A webhook acknowledgment alone is not evidence that analysis or persistence succeeded. Use the n8n execution log and the clinician dashboard to verify the completed flow.

### 5. Optional desktop offline synchronization

Use a separate fictional-data database. In the **backend** environment set `OFFLINE_SYNC_ENABLED=true` before startup; it is disabled by default. The browser's trusted server-inference path does not require this setting. The optional sync API accepts client-generated measurements, so do not enable it for real patient use before provenance checks and authorization are strengthened.

In the desktop client shell configure `API_BASE` (default `http://localhost:8000`) and a valid `PATIENT_TOKEN`, or a registered `PATIENT_DEVICE_TOKEN` that can be exchanged for a short-lived access token. Do not place tokens in Git or command examples with real values. Ensure the local queue belongs to the authenticated patient. `session_packager.py` sends `{"sessions": [...]}` to `/api/sync` with bearer authentication and removes acknowledged uploads; failed transmissions remain queued or are placed in the rejected queue. New records trigger agent analysis after commit; duplicate UUIDs do not trigger another run. The application attempts to flush its queue at session completion; this is not an always-on background sync service.

Browser live monitoring uses `/api/patients/{patient_id}/ai-live` via polling. Legacy desktop `/api/live_frame`, `/ws/live/{patient_id}` and direct `/api/sessions` uploads are intentionally disabled. The binary frame codec and resumable chunk endpoints are available as networking components, not demonstrated as part of the browser flow.

## Tests and evaluation

From `project/`, run `python -m pytest -q` and use the dashboard's Playwright tests after installing its dependencies. Use the agent fixtures and `agents/tests/checks/output.py` after verifying the contracts and workflow configuration.

For the E4 offline networking experiment, first correct the current harness to count exactly 20 unique expected sessions, fail when database counts cannot be obtained or duplicate records are accepted, save fresh results, and use an isolated test queue and valid matching clinician/patient credentials. It currently assumes patient database ID 1 and clinician DR001. To run after those fixes:

```bash
python experiments/e4_offline_sync.py run
python experiments/e4_offline_sync.py report
```

The checked-in E4 result is the earlier failed run (20 expected, zero received); no new successful experiment is claimed. Record actual test results and complete the proposed single-agent, multi-agent and human comparison; see [Project Details](docs/PROJECT_DETAILS.md).

## Privacy, licensing and safety

- Clinician approval is required before AI-generated coaching reaches the patient. The final gate is a prototype policy check, not a clinically validated safety guarantee.
- Use fictional data for the competition; restrict access to patient history and validate patient/clinician authorization before real deployment.
- Keep credentials, queues, session records, raw recordings and private databases out of Git. Rotate any exposed keys and sanitize workflow exports and history.
- See [data licenses](project/data/README.md). Confirm that REHAB24-6-derived assets (listed under CC BY-NC 4.0) are permitted for competition use and redistribution; do not redistribute restricted Fit3D data.

## Documentation

- [Proposal](docs/Proposal.docx)
- [System Workflow](docs/Workflow.md)
- [Project Details](docs/PROJECT_DETAILS.md)

Implementation reference: competition `main` commit `b44e78534bf970fd69e4f687dd8cf698f248e115`. Source inspection establishes wiring, not successful end-to-end execution. The required root `project-demo.mp4` and comparative results were not present at this snapshot.

**Team KinetiQ — University of Peradeniya**
