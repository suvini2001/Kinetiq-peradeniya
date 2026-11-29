# PhysioAI — System Workflow

Team KinetiQ | University of Peradeniya | Innodata AI Catalyst ’26

This document describes the checked-in components of the original repository and the intended competition integration. The dotted links in the architecture are integration points requiring end-to-end verification, not claims of a completed deployment.

## 1. End-to-end architecture

```mermaid
flowchart TD
    P[Patient follows clinician prescription] --> C{Capture mode}
    C --> L[Local OpenCV webcam]
    C --> B[Consented browser frame upload]
    B --> W[FastAPI AI routes and worker]
    L --> M[MediaPipe landmarks]
    W --> M
    M --> Q[Visibility, view checks, gap filling and filters]
    Q --> I[LightGBM angle correction or calibration fallback]
    I --> F[READY, CALIB and COUNT states]
    F --> R[Per-rep ROM, duration, flags and scores]
    R --> S[Session packaging and API storage]
    S --> D[(Session and prescription history)]
    S -. dispatch to verify .-> N[n8n Supervisor]
    D -. authorized context tools .-> N
    N --> A[Assessment Agent]
    A --> G[Progress Agent]
    G --> H[Coaching and Safety workflow]
    H --> T[Agent trace and structured output]
    T -. validate and persist to verify .-> D
    D --> UI[Clinician dashboard and history]
    UI -. review and approved instruction flow to verify .-> P
```

## 2. Movement capture and measurement

| Stage | Implementation | Output |
|---|---|---|
| Capture | `project/demo_cv.py`, `capture/`, `pose/landmarks.py` | RGB frames and pose landmarks |
| Quality checks | `visibility.py`, `vision/gap_fill.py`, `filters.py`, `capture/view_check.py` | Valid landmarks, view/quality flags, cleaned coordinates |
| Angles | `angles*.py`, `iml_live.py`, `shoulder_features.py`, `shoulder_live.py`, `calibration.py` | Joint angles with ML and calibration fallback |
| Repetition state | `exercise_state.py` | Valid repetitions, ROM, duration |
| Assessment | `assessment/rules.py`, `assessment/dtw.py`, `assessment/scorer.py` | Observable faults and quality score |
| Packaging | `session_packager.py` | Structured session data |

Configuration in `project/config.yaml` sets landmark visibility to 0.70, gap repair to a maximum of five frames and the default angle method to ML. The elbow I_ML model uses causal, streaming features with expanding session statistics and torso-length normalization. Its calibration curve is used while the model warms up or when features are unavailable. The shoulder model has its own feature stream and requires `data/population_curve_shoulder_front.json` for fallback. Synthetic DTW templates are marked uncalibrated: do not claim a validated DTW score until real calibration is performed.

The local mode processes raw frames locally. The separate browser mode sends consented JPEG frames to the configured FastAPI inference service and uses a private AI subprocess (`backend/ai_adapter.py`, `ai_worker.py`, `ai_routes.py`). The browser is not automatically equivalent to local-only processing. Document its data flow honestly in the demonstration.

## 3. Backend and networking

1. The clinician prescribes an exercise; the patient signs in and retrieves the authorized prescription.
2. The real-AI session captures frames and moves through READY, CALIB and COUNT; failed calibration does not produce a saved successful session.
3. Completed repetitions are packaged and saved to the backend using authenticated routes. SQLAlchemy models persist patient, prescription, session, repetition and fault records.
4. `backend/sync.py` implements device-token authentication, short-lived access tokens, idempotent session sync by `session_uuid`, and resumable chunk upload logic. `network/live_frame.py` and `/ws/live/{patient_id}` support live monitoring.
5. Session history is available for the clinician UI. The planned agent dispatch must attach the correct session and request identifiers and restrict the agent to authorized history.

Relevant routes in the checked-in backend include `/auth/login`, `/patient/login-secure`, `/patient/me`, `/api/prescriptions`, `/api/sessions`, `/api/patients/{patient_id}/sessions`, `/api/sync` and `/ws/live/{patient_id}`. The browser AI router adds its own session endpoints. The existence of a route does not by itself demonstrate successful integration.

## 4. Multi-agent collaboration in n8n

The original repository's `agents/workflows/Supervisor_integrated.json` defines an executable sequence of specialist nodes. The competition repository must include this export before the complete workflow can be reproduced.

```mermaid
flowchart TD
    E[Called workflow entry or manual scenario] --> T[Set Trend code]
    T --> A[Assessment Agent]
    AP[Structured output parser] -.-> A
    A --> AC[Collect Assessment]
    AC --> P[Progress Agent]
    PP[Structured output parser] -.-> P
    P --> PC[Collect Progress]
    PC --> B[Execute B4 Coaching Agent with Safety Agent]
    B --> TR[Build agent_trace A6]
```

| Component | Responsibility | Relevant exports / files |
|---|---|---|
| Supervisor | Orchestrates ordered specialist calls, collects outputs, builds trace | `Supervisor_integrated.json`, `supervisor.json` |
| Assessment | Interprets observed ROM, repetitions and quality/fault evidence | `assessment.json`, integrated Assessment Agent |
| Progress | Compares current measurements with available session history; flags insufficient evidence | `progress.json`, integrated Progress Agent |
| Coaching and safety | Drafts bounded form cues, checks risks, requests review | `B4-Coaching Agent_with_Safety Agent.json`, `B5-Safety Agent.json`, `B2-Rule Flags.json`, `B3-lookup cues.json` |
| Deterministic checks | Rule/validation logic and final-check component | `B7-Final Check.json`, `analysis_checks.py` |
| Tools and metrics | Retrieves case file, fault history and rep details; computes summaries | `get_case_file.json`, `get_fault_history.json`, `get_rep_details.json`, `engine/metrics.js` |

The inspected integrated workflow uses OpenRouter chat-model nodes for Assessment and Progress, with structured parsers, and passes collected context to the B4 subworkflow before building the trace. The proposal describes a supervisor LLM and a deterministic final safety gate; verify the actual selected workflow enforces that complete policy. The integrated export does not itself prove a live FastAPI webhook or a connected B7 final gate. Do not describe these as fully integrated until demonstrated.

## 5. Agent communication contract

The implementation uses structured JSON instead of passing unconstrained free text between every layer. The committed example uses `contract_version`, `request_id` and `session_id`. Agent outputs contain `metrics`, `assessment`, `progress`, `review`, `coaching`, `meta`, and optional `agent_trace`.

Illustrative synthetic output (not a measured trial result):

```json
{
  "contract_version": "1.0",
  "request_id": "demo-request-001",
  "session_id": 42,
  "metrics": {"reps_vs_target_pct": 80, "rom_vs_target_pct": 87},
  "assessment": {"quality_band": "fair", "summary_for_physio": "Review observed movement flags."},
  "progress": {"trend": "insufficient_data", "summary_for_physio": "No reliable historical comparison."},
  "review": {"needs_physio_attention": true, "flags": []},
  "coaching": {"patient_message": "", "status": "pending_review"},
  "meta": {"llm_status": "ok"},
  "agent_trace": []
}
```

**Contract cleanup:** `agents/contract/session_event.v1.schema.json` currently describes agent insights output, whereas `agent_insights.v1.schema.json` contains an example payload rather than a formal JSON Schema. Correct the names and add/verify a formal input event schema before claiming full input/output validation.

## 6. Safety and failure handling

The intended policy is to withhold unsupported advice, escalate uncertain or high-risk cases, avoid diagnosis and automatic prescription changes, and keep coaching pending clinician review. Verify B7 is invoked on every relevant output path and ensure malformed, missing or contradictory responses fail closed. Use `knowledge/cues.json` as the bounded cue library; clinician approval of the library must be confirmed before clinical use.

If n8n or the network is unavailable, measurement and local logging should continue independently; offline synchronization and retry behavior require a successful end-to-end test. The checked-in E4 result reports a failed run (20 expected sessions, zero received). Do not present loss-free synchronization as demonstrated.

## 7. Reproduction and demo sequence

- Follow the [README](../README.md) to install and run the local and browser prototypes.
- Start n8n with `project/agents/docker-compose.yml`; import the workflows and map OpenRouter credentials and subworkflow IDs to the local instance.
- Run a synthetic scenario using the manual Supervisor trigger, capture the Assessment, Progress, Coaching/Safety outputs and trace, and verify the final policy gate.
- Verify the backend dispatch and response storage using the same request/session identifiers. Test missing history, invalid inputs, unavailable tools and uncertain camera evidence.
- Show the clinician dashboard and verify that only authorized approved guidance reaches the patient.
- Record model/version, timings, costs and raw anonymized results for a fair baseline comparison. Use fictional identities and hide all credentials in the video.

## 8. Source provenance

Based on the original repository `https://github.com/suvini2001/AI-based-Physiotherapy-project-` (main commit `2bb5a757377e9bcc8ecfb30c1b4694000121d080`), competition snapshot `7cfd6bde6089b26572bc94533c1a95770949469d`, and the supplied PhysioAI proposal (sections 3–4, pages 5–6). Runtime testing was not performed for this documentation audit.
