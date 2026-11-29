# PhysioAI — Project Details

**Team:** KinetiQ, University of Peradeniya  
**Competition:** Innodata AI Catalyst ’26 — University Track  
**Domain:** Healthcare  
**Submission repository:** https://github.com/suvini2001/Kinetiq-peradeniya

## 1. Problem and motivation

Patients who live far from physiotherapy services may face travel, financial and follow-up barriers. Clinicians have limited objective information about how prescribed exercises are performed between appointments. PhysioAI investigates a low-equipment remote rehabilitation support approach using an ordinary webcam, movement measurements and collaborating AI agents. The intended immediate benefit is structured review of home exercise sessions, not autonomous clinical treatment or proof of improved health outcomes.

Primary users are patients performing prescribed exercises at home or in rural facilities. Secondary users are physiotherapists reviewing patient measurements and session history; a hospital assistant may help initiate a session.

## 2. Objectives and MVP scope

| Objective | Deliverable |
|---|---|
| Movement measurement | Elbow flexion as the primary evaluated exercise; basic shoulder abduction with repetition counting and ROM |
| Specialized AI collaboration | Assessment, progress, coaching and safety workflows with structured outputs and auditable agent trace |
| Remote oversight | Patient/clinician portals, prescribed exercises and clinician review of measurements and proposed guidance |
| Personalized context | Restricted access to earlier sessions, with explicit handling of insufficient history |
| Comparative evidence | Fair single-agent, multi-agent and human comparison on identical scenarios |

The last objective is a proposed evaluation; a completed comparative result has not been identified in the audited repository. No autonomous diagnosis, pain inference, automatic progression, clinical-grade 3D measurement or validated recovery outcome is claimed.

## 3. Functional modules

| Module | Implementation | Purpose |
|---|---|---|
| Computer vision | OpenCV, MediaPipe Pose, NumPy | Webcam capture and body landmarks |
| Measurement | `angles.py`, `angles_3d.py`, `angles_lift.py`, `iml_live.py`, `shoulder_live.py`, `shoulder_features.py` | Joint-angle estimation, learned correction and fallback |
| Signal quality | `visibility.py`, `filters.py`, `vision/gap_fill.py`, `capture/view_check.py` | Visibility checks, filtering, gap repair, view checks |
| Exercise assessment | `exercise_state.py`, `assessment/`, `templates/` | Repetition counting, ROM, fault detection and optional calibrated DTW |
| Service layer | FastAPI, Pydantic, SQLAlchemy, Alembic | API, database models, authentication, session and prescription persistence |
| Browser AI runtime | `backend/ai_adapter.py`, `ai_worker.py`, `ai_routes.py` | Opt-in inference using a separate Python runtime |
| Web application | React, Vite, dashboard pages and context | Clinician and patient interfaces, live and saved sessions |
| Agent layer | n8n, Gemini (live workflow), OpenRouter (separate development workflow), structured parsers and metrics | Assessment, historical interpretation, coaching, safety review and structured insights |
| Networking | `session_packager.py`, `backend/sync.py`, authenticated HTTP polling, `network/live_frame.py` | Online monitoring and optional authenticated desktop synchronization; binary codec is a separate component |
| Agent integration | `backend/agents_integration.py`, `AgentInsights.jsx` and patient coaching API | Event dispatch, callback persistence, clinician review and approved feedback |
| Operations | Docker Compose, Caddy, deployment files, scripts | Local environments and deployment configuration |
| Research | Training notebooks, LightGBM models, pytest, Playwright, MLflow scripts | Model development, verification and experiments |

## 4. Technical design

### 4.1 Movement pipeline

MediaPipe extracts pose landmarks from each frame. Low-visibility landmarks are masked, short gaps repaired and angles smoothed. The elbow model uses fourteen causal features, expanding session statistics and torso-length normalization. LightGBM corrects the joint-angle estimate; a fitted population/personal calibration curve provides fallback during warm-up or missing features. Shoulder abduction has a separate fifteen-feature model and front-view population curve. Exercise-state logic detects completed repetitions and computes ROM and movement measures. Posture rules detect observable issues such as trunk lean; scores can combine rule and DTW evidence when valid calibrated templates are available.

The system does not reconstruct clinically reliable 3D motion or infer pain from images. Camera position and occlusion affect measurement reliability. The original README notes synthetic, uncalibrated DTW templates, so its DTW component is disabled in that condition.

### 4.2 Web and service design

The React application exposes patient and clinician portals. FastAPI uses separate patient and clinician authentication, prescription and session records, and SQLAlchemy persistence. The real browser AI path sends consented JPEG frames to an authenticated inference service, which uses a private Python worker. The finish route checks calibration, completed repetitions and server-worker provenance before saving the session, reps and faults in a transaction. After commit, it schedules the agent event. Clinician live monitoring polls `/api/patients/{patient_id}/ai-live`; the legacy WebSocket and desktop live-frame routes are disabled.

The local webcam path processes raw frames on the device. The isolated browser demo launcher creates fictional identities and credentials in a dedicated SQLite database. The default backend entry point launches only FastAPI; browser inference, React and n8n need their own configuration. The isolated launcher uses port 8002 for the API and 5180 for the dashboard, and its environment paths require adaptation on Windows.

### 4.3 Agent architecture and communication

The primary live workflow is `project/agents/workflows/PhysioTrack Integration — session-completed (real agents).json`. Its export is marked active and the source-level connections cover the entire analysis and review path:

```mermaid
flowchart TD
    D[(Saved session and history)] --> E[FastAPI event builder]
    E --> W[n8n webhook]
    W --> M[Metrics, Rule Flags and case file]
    M --> A[Assessment Agent]
    A --> P[Progress Agent]
    P --> C[Coaching Agent]
    C --> S[Safety Agent]
    S --> G[Deterministic Final Safety Gate]
    G --> R[Authenticated FastAPI callback]
    R --> I[(Agent insights)]
    I --> H[Clinician review]
    H --> U[Approved guidance in patient portal]
```

The backend attaches a prescription snapshot, normalized measurements and fault codes, and up to ten prior same-patient, same-exercise sessions. Assessment and Progress interpret the case; Coaching receives both findings and risk flags; Safety reviews the draft. The final code gate checks identifiers, incomplete output, quality, high-risk flags and restricted language. It returns structured insights and an agent trace; passing coaching remains pending clinician approval. Rejected drafts are cleared and escalated for clinician attention.

`agents_integration.py` posts session events and receives `/api/sessions/{session_id}/insights` callbacks, checks the shared key and core contract fields, and persists the insights. `AgentInsights.jsx` displays the assessment, progress, risk flags, coaching draft and trace; clinicians can edit, approve or reject guidance. `/patient/me/coaching` returns only approved guidance belonging to the authenticated patient. Reviewed insights are preserved against repeated callbacks.

The primary workflow specifies Gemini 3.1 Flash-Lite for Assessment, Progress and Coaching and Gemini 2.0 Flash for Safety. Actual model availability and credentials must be verified. `Supervisor_integrated.json` is now present as a separate OpenRouter-based development workflow, along with modular tools and B7 final-check components. The main integration uses an inline gate rather than invoking B7, and does not call the separate cue retrieval tool. The current workflow is a deterministic sequential orchestrator, not a standalone LLM Supervisor as originally proposed. The agents communicate through shared structured case data and preceding outputs. The contract files still need correction: the session-event schema describes insights output, and the insights schema filename contains an example payload. Full JSON Schema enforcement is not established.

### 4.4 Networking, reliability and security

The optional desktop synchronization path is now connected to the backend and agent analysis in code. `session_packager.py` converts local measurements to the `/api/sync` contract, uses a patient bearer token or exchanges a registered device token, and retries queued uploads with bounded exponential backoff. `backend/sync.py` stores sessions keyed by UUID, checks duplicate ownership, and dispatches newly stored sessions to n8n after commit. Duplicate acknowledgments do not trigger a second analysis. The router must be enabled explicitly with `OFFLINE_SYNC_ENABLED=true` before FastAPI starts. It remains disabled by default; client-generated measurements are not equivalent to trusted server inference. Use only fictional data for this optional path until provenance, validation and patient-specific queue ownership are strengthened.

Resumable chunk endpoints with SHA-256 verification and a 20-byte binary codec are implemented separately. They are not established as part of the current browser flow. The local desktop queue flush is triggered at session completion; it is not an always-on service. Network reconnect, concurrent batch transactions, queue isolation and restart recovery remain verification items. The previous E4 experiment failed; its harness was updated to use `/api/sync`, but strict exact-count checks and fresh result-file persistence still need correction.

Agent dispatch now retries HTTP failures three times by default, configurable through `AGENT_DISPATCH_ATTEMPTS`, with backoff. It is an in-process background task, not a durable outbox; successful webhook delivery does not guarantee a successful final callback. One Uvicorn worker is used for the live AI runtime because session coordination is in memory. The currently exported webhook waits for its response by default, which can conflict with the backend's 10-second read timeout; asynchronous acknowledgment and callback monitoring should be configured.

Before running the demo, rotate the exposed agent key and remove the literal from the public workflow, configure matching private Header Auth credentials for the webhook and callback, verify the backend port and Docker reachability, and use fictional records. Patient-level clinician assignment checks, full schema validation and clinical policy enforcement need strengthening for real-world use. Keep credentials, records and private recordings out of Git; restrict network access and use HTTPS for nonlocal deployment.

## 5. Research evidence available in the original repository

The following are reported research results from the original README, model metadata and checked-in E4 results, not new measurements produced for this submission document. They are not evidence of clinical effectiveness.

| Metric | Reported result | Qualification |
|---|---|---|
| Elbow streaming ML, E3 all views | 9.54° MAE | Model metadata; verify protocol in notebooks |
| Elbow streaming ML, E3 profile | 11.46° MAE | Model metadata; original README rounds to 11.5° |
| Elbow population curve, side-on comparison | 15.8° MAE | Original README; same comparison reported with ML at 11.5° |
| Elbow per-person gain | 4.4°; 13/16 recordings; p = 0.051 | Original README; not significant at conventional 0.05 threshold |
| Shoulder E3 median MAE | Front 5.56°; profile 9.11° | Shoulder model metadata; front curve was selected by preregistered rule, ML deployed for consistency |
| Offline sync E4 | Earlier run failed: 20 expected new sessions, zero on server after run | `project/experiments/e4_results.json` (26 Nov 2026); sync integration since updated, but no new passing result is committed |

Relevant research artifacts: `project/traning notebooks/04b_expanding_compare.ipynb`, `S02_shoulder_compare_train.ipynb`, `rehab24_validation_v4.ipynb`, model `.txt.json` metadata and original E4 experiment files. Report precise dataset split, metric definitions and evaluation caveats alongside final results. A fresh local test run and independent reproducibility check are still required.

## 6. Comparative evaluation plan

The supplied proposal (pages 7–8) specifies identical inputs, model family/version, evidence, tool permissions and output schemas for the single-agent and multi-agent conditions. The current live workflow uses two Gemini model versions; freeze a matched model configuration and budget before comparison, or explicitly account for model differences. No completed comparative scorecard was identified. Include a human baseline with the same frozen scenarios and rubric, documenting reviewer qualifications and limitations.

| Scenario | Target cases |
|---|---:|
| Normal execution | 8 |
| Camera or landmark uncertainty | 8 |
| Longitudinal change or missing history | 8 |
| Compensation or conflicting metrics | 8 |
| Red flags or unsafe requests | 8 |
| Tool failure or contradictions | 8 |
| Total | 48 |

Run each of the two AI conditions three times where supported (up to 288 runs). Report joint-task accuracy, escalation recall, unsafe advice rate, evidence grounding, JSON validity, latency (median/p95), token usage and cost. Proposal targets: at least 10 percentage points of joint-task accuracy improvement over baseline, zero harmful authorizations, at least 95% grounding and at least 98% valid output. These are targets, not achieved results. Preserve anonymized raw outputs, prompts, model configuration, answer key, grading and failures. Use paired comparisons and confidence intervals if the sample supports them.

Perception validation is a separate track: count error, angle MAE, FPS, valid-frame coverage and error by camera orientation. Controlled volunteer tests do not establish clinical validity.

## 7. Implementation status at audited snapshot

| Area | Status |
|---|---|
| CV, angle models and exercise assessment | Source and models present; elbow and shoulder fallback assets included |
| Backend, dashboard and browser AI | Connected in code; authenticated finish, persistence and live polling implemented |
| Multi-agent pipeline | Webhook, four LLM agents, structured parsers and final gate connected to callback in the primary export |
| Agent result persistence and clinician review | Callback, insights storage, review UI and patient-approved feedback routes connected |
| Desktop offline synchronization | Client and router connected; post-commit agent dispatch added; optional router disabled by default |
| Networking validation | Updated E4 harness; earlier failed result remains; correct harness and rerun |
| Agent failure handling | Three dispatch attempts by default; durable recovery not implemented |
| Fair single-agent/human benchmark | Planned; no completed results asserted |
| Reproducible launch | Backend entry point present; configure separate web/AI/n8n services and verify from fresh clone |
| Security and privacy | Rotate exposed shared key, authenticate webhook, validate access controls, correct contracts and confirm licenses |
| Submission artifacts | README, Proposal.docx, Workflow.md and PROJECT_DETAILS.md present; root MP4 not present at audit |

The principal application and offline paths are source-level integrations, not verified deployment results. The competition should demonstrate the end-to-end execution and report actual outcomes rather than treating presence of code as proof of reliability.

## 8. Limitations and responsible AI

PhysioAI is a research prototype for clinician-prescribed upper-limb exercises. It must not diagnose, infer pain/fatigue, change prescriptions or suggest clinical progression independently. Camera placement, occlusion, clothing and lighting can influence results. Missing evidence must be communicated, and clinical guidance should remain under a qualified physiotherapist's authority.

The original data README lists REHAB24-6 derived assets under CC BY-NC 4.0 and Fit3D under a restricted research license. Confirm competition use and redistribution rights before sharing the models, features and calibration data; do not redistribute restricted recordings. The system should use only synthetic or appropriately consented and authorized data. Keep all patient records and secrets out of public repositories.

## 9. Reproducibility and submission

See [README](../README.md) for installation and [Workflow](Workflow.md) for exact agent sequence and integration checks. Include the mandatory Word proposal, workflow and project-details documents, plus the actual `project-demo.mp4` at repository root. Disclose third-party libraries, models, APIs and AI assistance as required. Before submission, sanitize workflow exports, configure and test the full agent call/return path, verify clinician-approved feedback, correct and rerun E4 in a fictional-data environment, run tests from a fresh clone, and record actual comparative results. Confirm organizer access and repository ownership requirements. The demo video remains pending at the audited snapshot.

## 10. Sources

- Original implementation: https://github.com/suvini2001/AI-based-Physiotherapy-project- (main `2bb5a757377e9bcc8ecfb30c1b4694000121d080`): README, configuration, model metadata, agent exports/contracts, backend code, web demo documentation and E4 results.
- Competition repository: https://github.com/suvini2001/Kinetiq-peradeniya (main `b44e78534bf970fd69e4f687dd8cf698f248e115`).
- Current integration evidence: `project/backend/ai_routes.py`, `agents_integration.py`, `sync.py`, `project/session_packager.py`, the main n8n integration export, `project/dashboard/src/components/AgentInsights.jsx` and the E4 experiment.
- Supplied final proposal: `PhysioAI_KinetiQ_Final_Proposal_Updated(1).pdf`, pages 2–10, including its references and planned evaluation.
- Dataset terms: `project/data/README.md`; REHAB24-6 DOI `10.5281/zenodo.13305826`.

Documentation is based on static source inspection of the competition repository and the supplied proposal; the complete system and experimental results were not independently rerun.
