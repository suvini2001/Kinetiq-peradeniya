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
| Agent layer | n8n, OpenRouter, structured parsers, metrics tools and cue library | Assessment, historical interpretation, coaching and safety review |
| Networking | `backend/sync.py`, `network/live_frame.py`, WebSocket routes | Live updates and offline sync mechanisms |
| Operations | Docker Compose, Caddy, deployment files, scripts | Local environments and deployment configuration |
| Research | Training notebooks, LightGBM models, pytest, Playwright, MLflow scripts | Model development, verification and experiments |

## 4. Technical design

### 4.1 Movement pipeline

MediaPipe extracts pose landmarks from each frame. Low-visibility landmarks are masked, short gaps repaired and angles smoothed. The elbow model uses fourteen causal features, expanding session statistics and torso-length normalization. LightGBM corrects the joint-angle estimate; a fitted population/personal calibration curve provides fallback during warm-up or missing features. Shoulder abduction has a separate fifteen-feature model and front-view population curve. Exercise-state logic detects completed repetitions and computes ROM and movement measures. Posture rules detect observable issues such as trunk lean; scores can combine rule and DTW evidence when valid calibrated templates are available.

The system does not reconstruct clinically reliable 3D motion or infer pain from images. Camera position and occlusion affect measurement reliability. The original README notes synthetic, uncalibrated DTW templates, so its DTW component is disabled in that condition.

### 4.2 Web and service design

The React dashboard exposes patient and clinician interfaces. The backend uses authenticated routes, distinct patient/clinician roles, prescription and session records, and a live monitoring channel. The real browser AI path sends consented frames to a configured API, which uses a private inference subprocess. The local webcam path can run without sending raw frames to a remote inference service. The original isolated demo launcher creates fictional data and private credentials in a separate SQLite database. Deployment to production and clinical validation are outside MVP scope.

### 4.3 Agent architecture

The integrated Supervisor export in the original repository executes Assessment, then Progress, then the B4 Coaching/Safety subworkflow, and builds an agent trace. Specialist outputs use structured parsers; OpenRouter is the provider in the inspected integrated export. Additional n8n exports provide case-file/history/rep retrieval, rule flags, cue lookup, safety and final checks. The supervisor design in the proposal is a target architecture; the actual integrated export is a sequential orchestration workflow and does not itself demonstrate a standalone supervisor LLM or a live API-to-n8n connection.

The intended deterministic safety policy can reject unsupported conclusions, disallowed exercise changes and unsafe messages. The B7 final-check component exists, but its invocation on every final output path, backend persistence and clinician approval must be verified. The agent contract uses request/session identifiers and structured metrics, assessment, progress, review, coaching, metadata and trace. The contract files require cleanup: the session-event schema describes output, and the insights schema filename currently contains an example payload.

### 4.4 Reliability and security

The sync module includes device-token login, short-lived access tokens and an idempotency mechanism keyed by session UUID. The live inference demo uses one Uvicorn worker because session coordination is in memory. Use fictional records, distinct secrets, HTTPS for nonlocal access, least-privilege credentials and restricted history tools. Never commit patient data or private environment files. Timeouts, retries, failure handling, full authorization checks and end-to-end review flow need testing before deployment.

## 5. Research evidence available in the original repository

The following are reported research results from the original README and model metadata, not new measurements produced for this submission document. They are not evidence of clinical effectiveness.

| Metric | Reported result | Qualification |
|---|---|---|
| Elbow streaming ML, E3 all views | 9.54° MAE | Model metadata; verify protocol in notebooks |
| Elbow streaming ML, E3 profile | 11.46° MAE | Model metadata; original README rounds to 11.5° |
| Elbow population curve, side-on comparison | 15.8° MAE | Original README; same comparison reported with ML at 11.5° |
| Elbow per-person gain | 4.4°; 13/16 recordings; p = 0.051 | Original README; not significant at conventional 0.05 threshold |
| Shoulder E3 median MAE | Front 5.56°; profile 9.11° | Shoulder model metadata; front curve was selected by preregistered rule, ML deployed for consistency |
| Offline sync E4 | Failed: 20 expected new sessions, zero on server after run | `experiments/e4_results.json`; investigate and rerun before claiming reliability |

Relevant research artifacts: `project/traning notebooks/04b_expanding_compare.ipynb`, `S02_shoulder_compare_train.ipynb`, `rehab24_validation_v4.ipynb`, model `.txt.json` metadata and original E4 experiment files. Report precise dataset split, metric definitions and evaluation caveats alongside final results. A fresh local test run and independent reproducibility check are still required.

## 6. Comparative evaluation plan

The supplied proposal (pages 7–8) specifies identical inputs, model family/version, evidence, tool permissions and output schemas for the single-agent and multi-agent conditions. Include a human baseline with the same frozen scenarios and rubric, documenting reviewer qualifications and limitations.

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
| CV, angle models and exercise assessment | Source and models present; shoulder fallback asset still needs transfer |
| Backend, dashboard and browser AI | Code present; runtime not tested during documentation audit |
| Multi-agent workflows | Components present; integrated Supervisor export must be copied from original repository |
| Final policy and clinician approval | Components/design present; complete enforcement and UI return path require verification |
| Offline synchronization | Code present; recorded E4 experiment failed |
| Fair single-agent/human benchmark | Planned; no completed results asserted |
| Reproducible launch | Backend entry point present; separate web/AI/n8n setup needed |
| Dataset and privacy compliance | Confirm licenses, asset permissions and remove sensitive runtime files before submission |

## 8. Limitations and responsible AI

PhysioAI is a research prototype for clinician-prescribed upper-limb exercises. It must not diagnose, infer pain/fatigue, change prescriptions or suggest clinical progression independently. Camera placement, occlusion, clothing and lighting can influence results. Missing evidence must be communicated, and clinical guidance should remain under a qualified physiotherapist's authority.

The original data README lists REHAB24-6 derived assets under CC BY-NC 4.0 and Fit3D under a restricted research license. Confirm competition use and redistribution rights before sharing the models, features and calibration data; do not redistribute restricted recordings. The system should use only synthetic or appropriately consented and authorized data. Keep all patient records and secrets out of public repositories.

## 9. Reproducibility and submission

See [README](../README.md) for installation and [Workflow](Workflow.md) for exact agent sequence and integration checks. Include the mandatory Word proposal, workflow and project-details documents, plus the actual `project-demo.mp4` at repository root. Disclose third-party libraries, models, APIs and AI assistance as required. Before submission, transfer missing files, verify the full agent call/return path, run the tests from a fresh clone and record actual results. Confirm organizer access and repository ownership requirements.

## 10. Sources

- Original implementation: https://github.com/suvini2001/AI-based-Physiotherapy-project- (main `2bb5a757377e9bcc8ecfb30c1b4694000121d080`): README, configuration, model metadata, agent exports/contracts, backend code, web demo documentation and E4 results.
- Competition repository: https://github.com/suvini2001/Kinetiq-peradeniya (main `7cfd6bde6089b26572bc94533c1a95770949469d`).
- Supplied final proposal: `PhysioAI_KinetiQ_Final_Proposal_Updated(1).pdf`, pages 2–10, including its references and planned evaluation.
- Dataset terms: `project/data/README.md`; REHAB24-6 DOI `10.5281/zenodo.13305826`.

Documentation is based on static source inspection and the proposal; the complete system and experimental results were not independently rerun.
