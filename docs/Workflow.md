# PhysioAI — System Workflow

**Team KinetiQ | University of Peradeniya | Innodata AI Catalyst ’26**

This document describes the competition repository's current source-level integration: local and browser acquisition, FastAPI persistence, optional offline synchronization, the n8n multi-agent workflow, final safety validation and clinician-approved patient feedback. It distinguishes implemented connections from runtime verification and proposed evaluation.

## 1. End-to-end architecture

```mermaid
flowchart TD
    P[Patient follows clinician prescription] --> C{Capture mode}
    C --> L[Local OpenCV webcam]
    C --> B[Consented browser JPEG upload]
    B --> W[Authenticated FastAPI AI routes and worker]
    L --> M[Local pose and ML pipeline]
    W --> N[Server pose and ML pipeline]
    M --> R1[Local repetition measurements and session JSON]
    N --> R2[Trusted calibrated repetition measurements]
    R1 --> Q[Session packager and offline queue]
    Q --> S[Authenticated sync API - optional demo mode]
    R2 --> F[Authenticated finish endpoint]
    S --> D[(Sessions, reps, faults and prescriptions)]
    F --> D
    D --> E[Build event with prescription and same-patient history]
    E --> H[n8n session-completed webhook]
    H --> A[Assessment Agent]
    A --> G[Progress Agent]
    G --> K[Coaching Agent]
    K --> T[Safety Agent]
    T --> V[Final Safety Gate and trace]
    V --> X[Authenticated insights callback]
    X --> Y[(Agent insights)]
    Y --> UI[Clinician dashboard and approval]
    UI --> U[Patient portal - approved coaching only]
    W --> LIVE[Clinician live view via HTTP polling]
```

The arrows represent implemented code paths. Configuration, credentials, actual execution, synchronization reliability and clinical safeguards require verification; this diagram does not assert that a complete deployment has passed testing.

## 2. Movement capture and measurement

| Stage | Implementation (relative to `project/`) | Output |
|---|---|---|
| Capture | `demo_cv.py`, `capture/`, `pose/landmarks.py` | RGB frames and pose landmarks |
| Quality checks | `visibility.py`, `vision/gap_fill.py`, `filters.py`, `capture/view_check.py` | Valid landmarks, view/quality flags, cleaned coordinates |
| Angles | `angles*.py`, `iml_live.py`, `shoulder_features.py`, `shoulder_live.py`, `calibration.py` | Joint angles with learned correction and fallback |
| Repetition state | `exercise_state.py` | Valid repetitions, ROM, duration |
| Assessment | `assessment/rules.py`, `assessment/dtw.py`, `assessment/scorer.py` | Observable faults and quality score |
| Local packaging | `session_packager.py` | Structured session data and queued upload |
| Browser packaging | `backend/ai_routes.py`, `ai_worker.py`, `ai_adapter.py` | Server-generated inference results and persisted session |

`config.yaml` configures landmark visibility at 0.70, short gap repair up to five frames and ML angle estimation. The elbow I_ML model uses causal streaming features, expanding session statistics and torso-length normalization. A calibration curve provides fallback during warm-up or missing features. The shoulder model has a separate feature stream, and its `data/population_curve_shoulder_front.json` fallback asset is now included. Synthetic DTW templates remain uncalibrated; a clinically validated DTW score is not claimed.

The local mode processes raw video locally. The browser mode sends consented JPEG frames to FastAPI and uses a private inference subprocess. This is a different data boundary, not local-only processing. The browser finish endpoint requires a calibrated session with completed repetitions and trusted server-worker output before saving research measurements.

## 3. Backend and networking

### 3.1 Online browser path

1. A clinician authenticates and prescribes an exercise; the patient signs in and retrieves the prescription.
2. The browser starts an authenticated inference session and sends bounded JPEG frames to the backend. The AI worker executes READY, CALIB and COUNT. Failed calibration or no completed repetitions does not save a successful session.
3. `ai_routes.py` persists the session, repetitions and faults through SQLAlchemy in a database transaction. After a successful commit, it schedules `send_session_event(saved.id)` via FastAPI `BackgroundTasks`.
4. `agents_integration.py` builds an event with normalized quality and fault codes, the prescription snapshot and up to ten previous same-patient, same-exercise sessions, newest first. It sends the event to n8n with a request identifier and `X-Agent-Key` when configured.
5. The clinician live view polls the authenticated `/api/patients/{patient_id}/ai-live` endpoint. Browser live monitoring uses HTTP polling, not the legacy WebSocket route.

### 3.2 Local desktop and offline synchronization

```mermaid
flowchart TD
    A[Desktop CV session completed] --> B[Session JSON and stable UUID]
    B --> C[Obtain patient access token]
    C --> D[POST /api/sync]
    D --> E{Server acknowledgment}
    E -->|Stored| F[Commit session, reps and faults]
    E -->|Duplicate for same patient| G[Remove acknowledged queue item]
    E -->|Network or retryable failure| Q[Local offline_queue.json]
    E -->|Non-retryable rejection| R[Rejected queue handling]
    Q --> H[Flush queue with bounded exponential backoff]
    H --> C
    F --> I[Schedule agent dispatch after commit]
    F --> G
```

`session_packager.py` now shapes local measurements into the `/api/sync` contract and attaches a patient bearer token. It accepts `PATIENT_TOKEN`, or obtains a short-lived token from `/api/device/login` using a registered `PATIENT_DEVICE_TOKEN`. `backend/sync.py` derives the patient from the token rather than trusting the submitted patient ID, detects duplicates by `session_uuid` and schedules n8n analysis for newly stored sessions after commit. It rejects conflicting UUID ownership. The desktop application calls `flush_queue()` and `post_session()` at session completion; retries are bounded, not a persistent always-on service.

The router is included only with `OFFLINE_SYNC_ENABLED=true`, set before backend startup. It remains disabled by default because the optional path accepts client-generated measurements. Enable it only in an isolated fictional-data demo until measurement provenance and patient-specific queue ownership are validated. Queue writes, token refresh, batch transaction handling and restart recovery need further reliability tests. The desktop's raw frames are not uploaded through this sync path.

`backend/sync.py` also implements resumable chunk endpoints with SHA-256 completion checks, and `network/live_frame.py` implements a 20-byte binary codec. Their presence does not establish integrated browser use. Legacy `/api/live_frame`, `/ws/live/{patient_id}`, `/api/launch-session` and direct measurement uploads through `/api/sessions` are intentionally disabled.

### 3.3 Relevant API routes

| Route | Purpose |
|---|---|
| `POST /auth/login` | Clinician authentication |
| `POST /patient/login-secure` | Patient authentication |
| `GET /patient/me` | Patient profile and prescription context |
| `POST /api/prescriptions` | Clinician prescription |
| `POST /patient/me/ai-sessions` | Start browser AI session |
| `POST /patient/me/ai-sessions/{session_id}/frame` | Submit authenticated JPEG frame |
| `POST /patient/me/ai-sessions/{session_id}/finish` | Persist trusted completed session |
| `GET /api/patients/{patient_id}/ai-live` | Poll live browser session |
| `POST /api/device/login` | Exchange device token (optional sync router) |
| `POST /api/sync` | Authenticated idempotent offline uploads (optional) |
| `GET /api/patients/{patient_id}/sessions` | Session history |
| `POST /api/sessions/{session_id}/insights` | Agent callback with shared key |
| `GET /api/sessions/{session_id}/insights` | Clinician reads AI insights |
| `POST /api/insights/{insight_id}/review` | Clinician approval or rejection |
| `GET /patient/me/coaching` | Patient receives approved coaching only |

Clinician role checks are implemented; patient-level clinician assignment restrictions across all routes still require verification and strengthening before real use.

## 4. Multi-agent collaboration in n8n

### 4.1 Primary live integration workflow

The competition repository includes [`PhysioTrack Integration — session-completed (real agents).json`](../project/agents/workflows/PhysioTrack%20Integration%20%E2%80%94%20session-completed%20%28real%20agents%29.json). Its webhook receives the FastAPI event, coordinates four LLM specialists and returns the final structured result to FastAPI. The export is marked active. Import, credential selection and activation in a running n8n instance are still required.

```mermaid
flowchart TD
    E[POST session-completed webhook] --> M[A1 Metrics]
    M --> R[Rule Flags]
    R --> C[Build case_file]
    C --> T[Set Trend]
    T --> A[Assessment Agent]
    AP[Assessment parser] -.-> A
    A --> AC[Collect Assessment]
    AC --> P[Progress Agent]
    PP[Progress parser] -.-> P
    P --> PC[Collect Progress]
    PC --> CI[Prepare Coaching Input]
    CI --> CO[Coaching Agent]
    CP[Coaching parser] -.-> CO
    CO --> CC[Collect Coaching]
    CC --> SI[Prepare Safety Input]
    SI --> S[Safety Agent]
    SP[Safety parser] -.-> S
    S --> SC[Collect Safety]
    SC --> V[Final Safety Gate]
    V --> H[POST insights to API]
```

| Component | Responsibility | Information passed |
|---|---|---|
| Workflow orchestrator | Deterministically sequences specialist calls and collects outputs | Session event, case file and agent outputs |
| A1 Metrics / Rule Flags | Computes target percentages, fault counts, quality and history statistics | Structured metrics and risk flags |
| Assessment Agent | Interprets measured ROM, repetitions, quality and observable faults | Quality band, findings and clinician summary |
| Progress Agent | Compares current and historical measurements; reports insufficient history | Trend, findings and clinician summary |
| Coaching Agent | Drafts bounded, non-diagnostic movement guidance | Findings from both specialists, rule flags and fault codes |
| Safety Agent | Reviews the coaching draft against safety instructions | Verdict and issues |
| Final Safety Gate | Checks identifiers, quality, flags, summaries and restricted language; assembles output | Structured insights, review state, validation warnings and agent trace |
| Callback | Sends complete final-gate JSON to FastAPI | Matching session/request identifiers and authenticated header |

The primary workflow uses Gemini chat-model nodes: the audited Assessment, Progress and Coaching nodes specify `models/gemini-3.1-flash-lite`, and Safety specifies `models/gemini-2.0-flash`. Credentials and model availability need to be configured and verified. The orchestration is sequential, not a separate autonomous LLM Supervisor. The agents collaborate through structured case and result fields rather than separate independent chat responses.

### 4.2 Supporting and development workflows

`Supervisor_integrated.json` is now included; it is a separate OpenRouter-based development workflow executing Assessment, Progress and B4 Coaching/Safety. Other exports (`assessment.json`, `progress.json`, `B2-Rule Flags.json`, `B3-lookup cues.json`, `B4-Coaching Agent_with_Safety Agent.json`, `B5-Safety Agent.json`, `B7-Final Check.json`, `get_case_file.json`, `get_fault_history.json`, `get_rep_details.json`) provide reusable experimentation, tool and safety components. `engine/metrics.js`, `knowledge/cues.json` and fixtures support structured analysis. The primary webhook workflow has its own inline final gate; it does not invoke the separate B7 workflow or cue-lookup tool. The existence of a cue library does not prove retrieval grounding or clinician validation.

## 5. Agent communication contract

### 5.1 Session event sent by FastAPI

The event uses `contract_version`, `request_id`, `patient`, `prescription`, `session` and `history`. The request identifier is the session UUID when available, otherwise `session-<database_id>`. History is bounded to ten earlier sessions of the same patient and exercise. Quality values are normalized to 0–1 and faults mapped to stable codes. Patient names and raw video are not included in this n8n event, but session data remain sensitive.

Illustrative fictional input (not a measured trial):

```json
{
  "contract_version": "1.0",
  "request_id": "session-42",
  "patient": {"id": 1},
  "prescription": {"exercise": "elbow_flexion", "target_reps": 1, "target_rom": 90},
  "session": {
    "session_id": 42,
    "date": "2026-11-29T12:00:00Z",
    "exercise": "elbow_flexion",
    "total_reps": 1,
    "mean_rom": 80,
    "mean_quality": 0.7,
    "reps": [{"rep_number": 1, "rom": 80, "max_angle": 120, "min_angle": 40, "duration_s": 2.5, "quality": 0.7, "faults": []}]
  },
  "history": []
}
```

### 5.2 Agent insights returned by n8n

The final callback carries the original session/request identifiers and the `metrics`, `assessment`, `progress`, `review`, `coaching`, `meta` and `agent_trace` objects. The backend checks its shared key, identifier consistency, required fields and permitted coaching statuses before storing the result. Reviewed insights are preserved against duplicate callbacks. An illustrative successful **draft**, not a clinical authorization:

```json
{
  "contract_version": "1.0",
  "request_id": "session-42",
  "session_id": 42,
  "metrics": {"reps_vs_target_pct": 100, "rom_vs_target_pct": 89, "sessions_in_history": 0},
  "assessment": {"quality_band": "fair", "summary_for_physio": "Review the recorded movement quality."},
  "progress": {"trend": "insufficient_data", "summary_for_physio": "No reliable historical comparison."},
  "review": {"needs_physio_attention": false, "flags": [], "safety_verdict": "approve", "safety_issues": []},
  "coaching": {"patient_message": "Follow the movement technique prescribed by your physiotherapist.", "cue_ids": [], "status": "pending_review"},
  "meta": {"workflow_version": "int-2", "llm_status": "ok", "validation_errors": []},
  "agent_trace": [{"step": 1, "from": "pipeline", "to": "assessment", "reply_summary": "Recorded movement reviewed."}]
}
```

The actual output includes additional computed metrics and a full trace. Contract cleanup remains necessary: `agents/contract/session_event.v1.schema.json` describes insights output, while `agent_insights.v1.schema.json` contains an example rather than a formal schema. The backend currently performs partial contract checks; full input/output JSON Schema validation is not established.

## 6. Safety, review and failure handling

The inline Final Safety Gate checks missing identifiers, empty coaching, non-approval by the Safety Agent, missing summaries, high-severity rule flags, poor or missing quality and restricted language. For rejected output it clears the coaching message and sets `fallback` or `needs_physio_rewrite`, flags clinician attention and records validation errors. Passing drafts remain `pending_review`, never automatically approved. These checks are a prototype safety layer, not comprehensive clinical validation.

FastAPI stores insights in `agent_insights`. `AgentInsights.jsx` fetches and displays assessment, progress, flags, validation warnings, draft and trace. Clinicians can edit, approve or reject the draft. `/patient/me/coaching` returns only approved coaching for the authenticated patient. The separate patient portal displays that message.

`send_session_event()` now retries failed HTTP requests three times by default (`AGENT_DISPATCH_ATTEMPTS`), with bounded backoff. Browser measurements are committed before dispatch, and offline desktop measurements can be queued. There is not yet a durable agent outbox, callback-completion tracking or guaranteed recovery after restart. A webhook acknowledgment is not proof of successful agent execution.

Security configuration must be completed before use: rotate the exposed callback key, replace the hardcoded value with a private n8n credential, authenticate the incoming webhook, restrict ports and clinician access, and use fictional data. Verify that the API is reachable from n8n with the correct port (8000 or 8002). The active workflow currently waits for its response by default; configure an immediate webhook acknowledgment for background dispatch or reconcile the request timeout with actual execution time. Test the callback independently.

The checked-in E4 result still records the old failed synchronization run (20 expected, zero received). The client and router have since been connected, but valid new reliability results are outstanding. The updated E4 harness needs strict exact-count assertions and result-file persistence before its report can be relied on.

## 7. Reproduction and competition demo sequence

1. Follow the [README](../README.md) to install the CV and web environments. Start n8n and import the primary Gemini workflow, configure private authentication and publish it.
2. Verify one fictional patient and prescription. Start a real browser AI session, complete calibrated repetitions and save the session.
3. Inspect the n8n execution: metrics, rule flags, Assessment, Progress, Coaching, Safety, final gate and successful callback. Match the same request and session identifiers in the backend.
4. Open the clinician's selected session and review the trace and AI insights. Edit and approve appropriate coaching, then verify it appears in the patient portal. Verify rejected or unapproved advice is not shown.
5. Replay a synthetic case with missing history or poor quality and verify that escalation/fallback is recorded. Check unavailable service, invalid authentication and duplicate callbacks.
6. In a separate fictional-data demo, enable the optional sync router and verify the local queue, reconnection, duplicate detection and post-sync agent dispatch. Correct and rerun the E4 harness and save actual results before making reliability claims.
7. Record actual model versions, timing, cost, failures and outputs for the planned fair comparison; hide credentials and use fictional records in the demo video.

## 8. Source provenance

- Competition repository: https://github.com/suvini2001/Kinetiq-peradeniya — audited `main` commit `b44e78534bf970fd69e4f687dd8cf698f248e115`.
- Main implementation: `project/backend/ai_routes.py`, `agents_integration.py`, `sync.py`, `project/session_packager.py`, the live n8n export, `project/dashboard/src/components/AgentInsights.jsx`, `project/experiments/e4_offline_sync.py` and `e4_results.json`.
- Original implementation: https://github.com/suvini2001/AI-based-Physiotherapy-project- — commit `2bb5a757377e9bcc8ecfb30c1b4694000121d080`.
- Supplied PhysioAI proposal, sections 3–4 (pages 5–6) and evaluation plan (pages 7–8).

This document is based on static source inspection. It does not claim independently executed end-to-end tests, completed comparative experiments or clinical validation.
