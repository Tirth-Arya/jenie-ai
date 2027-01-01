# Jenie — Hackathon Demo Script (2 min 40 sec)

Target: clear, cohesive **Screenshot-to-Action** story under 3 minutes.

## Pre-Demo Prep (Before Recording)
1. Ensure `.env` has valid `NEBIUS_API_KEY` and `TAVILY_API_KEY` (never open `.env` on camera!).
2. Verify connectivity:
   ```powershell
   python -m jenie check --live
   ```
3. Generate the clean sample screenshot (zero personal data):
   ```powershell
   python -m jenie generate-sample --output data/uploads/sample_assignments.png
   ```
4. Reset a clean demo DB if needed by deleting `data/database/jenie.db` (it re-initializes automatically).

## Scenes

| Time | Scene | Command / Action | Talking Point |
|---|---|---|---|
| 0:00–0:20 | Problem & Intro | Show `sample_assignments.png` briefly | "Important dates live scattered in screenshots and notes. Jenie turns them into approved, persistent action." |
| 0:20–0:55 | Screenshot → Nemotron | `python -m jenie analyze-image data/uploads/sample_assignments.png` | "NVIDIA Nemotron 3.5 Super VL on Nebius Token Factory extracts structured JSON, flags TBD dates instead of guessing, and hashes the image to prevent duplicates." |
| 0:55–1:30 | Approval & Memory | Approve the DBMS & Python tasks; reject or review the uncertain TBD item; run `python -m jenie tasks` and `python -m jenie logs` | "Nothing mutates SQLite without explicit approval. Every decision is recorded in `action_logs`." |
| 1:30–2:00 | Live Tavily Research | `python -m jenie search "Python file handling and OOP exam prep"` | "At runtime, Tavily fetches live sources and Nemotron synthesizes findings while preserving original URLs." |
| 2:00–2:20 | Daily Briefing | `python -m jenie today` | "Jenie combines saved tasks, deadlines, and memories into a prioritized daily briefing grounded in real state." |
| 2:20–2:40 | Architecture & Wrap | Show `docs/architecture.md` diagram | "Direct Nebius Token Factory API, fixed tool allowlist, fail-closed approvals, local SQLite, MIT-licensed." |
