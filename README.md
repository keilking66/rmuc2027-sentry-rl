# RMUC 2027 2.5D Layered Tactical Sentry RL

A 2.5D layered tactical simulation and PPO training framework designed for RMUC 2027 autonomous sentry decision-making.

## Key Features

- **Layered 25 Hz / 2 Hz Architecture**:
  - Low-level physics, waypoint navigation, weapon cooldown (8–10 Hz), barrel heat/cooling, ammo, and 2.5D line-of-sight (LOS) run at **25 Hz** (`dt = 0.04s`).
  - High-level RL tactical decisions run at **2 Hz** (`decision_dt = 0.5s`, 12–13 physics substeps per step) with **event interrupts** (significant damage taken, target killed/spotted, Hero-Engineer phase transitions).
- **Merged Hero-Engineer 3-Phase State Machine**:
  - Parameterized `mining -> mounting_barrel -> combat` lifecycle driven by `match_time_s`, ready for exact 2027 rule timings.
- **Per-Robot Independent RNG Streams**:
  - Each robot owns an isolated `np.random.Generator` seeded deterministically from the episode seed and robot ID, preventing RNG coupling across units.
- **Relative / Semantic Observations**:
  - Observation vectors encode match clock, unit phases, relative positions/HP/heat/ammo, and buff/outpost/base states without hardcoded 2026 coordinates.
- **Multi-Style Opponent Pool & PPO**:
  - Scripted opponents (`rush`, `kite`, `miner_focus`, `defend`) plus a callable self-play policy interface.
  - Self-contained PPO trainer with time-aligned `gamma = 0.99` (~50s horizon at 2 Hz), GAE, and opponent-pool sampling (PyTorch when available, pure-NumPy fallback otherwise).

## Quick Start

```bash
pytest
```
