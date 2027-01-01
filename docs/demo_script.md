# Jenie — Hackathon Demo Script (2 min 45 sec)

Cohesive **Desktop App + CLI** walkthrough highlighting **NVIDIA Nemotron 3.5 Super VL on Nebius Token Factory** and **Tavily Search**.

## Before Recording
1. Keep `.env` closed and off-screen at all times.
2. Verify live connectivity: `python -m jenie check --live`
3. Start with a clean database (optionally remove `data/database/jenie.db` so it initializes fresh).
4. Launch the desktop app: `python -m jenie app`

## Scenes

| Time | Scene | Action in App | Key Message |
|---|---|---|---|
| 0:00–0:20 | Intro & Home | Open `Home` ("Good evening, Arya.") and run one quick chat question | "Scattered screenshots and deadlines shouldn't stay stuck in folders. Jenie turns context into approved, executable plans." |
| 0:20–1:00 | Screenshot → Nemotron VL | Switch to `Capture`, click **Try sample screenshot** (or paste a snip with `Ctrl+V` / drop a PDF) | "NVIDIA Nemotron 3.5 Super VL on Nebius Token Factory extracts structured tasks, flags TBD dates instead of guessing, hashes the file against duplicates, and checks deadline collisions." |
| 1:00–1:30 | Inline Edit & Approve | Edit the flagged `TBD` date inline right on the card, click **Approve**, approve the high-priority tasks, click **Build plan →** | "Nothing touches SQLite until you approve. Editing uncertain dates inline keeps the human in control." |
| 1:30–2:05 | Chained Tavily + Nemotron Plan | On `Tasks`, watch **Build plan** pull live Tavily links + 4 Nemotron sub-steps; check off step 1; click **Export .ics** | "Tavily live search and Nemotron chain together to turn each deadline into a step-by-step checklist with real references—and export straight to any calendar." |
| 2:05–2:25 | Live Trace & Audit Log | Click **`trace`** in the top-right to reveal exact live Nebius/Nemotron/Tavily latencies and steps; show `Queue` audit log | "100% live runtime execution, fixed tool allowlist, fail-closed approvals, local SQLite." |
| 2:25–2:45 | CLI & Wrap | Run `python -m jenie today` briefly in PowerShell | "Works as both a clean desktop app and a fast CLI. Open-source MIT." |
