# Zafarayla

A hand-built reflex agent that learns to play **NieR:Automata** on Linux —
shared human/machine control, online self-imitation, and a kernel-level kill switch.
Author: **VeritySH**. Single-machine research prototype.

## Demo

<!-- Embed the recorded demonstration here (drag the mp4 into the GitHub editor). -->
[*Demonstration video attached with the first release.*](https://github.com/user-attachments/assets/5463190b-74ef-45d5-8c0c-a93e539b5f1d)

## What it is

- **Zero-copy vision** — frames arrive through the obs-vkcapture Vulkan layer as a
  mapped dmabuf; no screen scraping, no encode round-trip.
- **Reflex brain** — 4-frame stacked CNN with 14 intent channels plus hazard and
  value heads, running a 60 Hz control loop.
- **Shared control** — a dedicated input owner arbitrates human vs machine per
  channel; grab WASD any time, the agent keeps dodge authority and records your
  corrections as protected teaching data.
- **Online learning** — each generation: play 90 s, filter self-play by future
  reward, merge teaching at higher weight, retrain, validate, commit.
- **Kernel-level kill switch** — SEVER unloads the uinput module, destroying the
  virtual input device even if userspace is wedged. Closing the panel does NOT
  stop the agent.

## Architecture

    NieR:Automata (Proton/Wine)
       |  obs-vkcapture Vulkan layer (dmabuf, zero-copy)
       v
    feed.py ----> orchestrator_v7.py   (brain, 60 Hz, calibration, trainer)
                    |  4-frame CNN: 14 intents + hazard + value heads
                    |  self-play -> filtered replay pool -> retrain per generation
                    v
              input_box.py   (separate process: stdlib + numpy + evdev only)
                    |  per-channel human/machine arbitration
                    |  replies with post-arbitration applied labels = training truth
                    v
              uinput virtual keyboard ----> game

    SEVER: rmmod uinput -> synthetic input destroyed at kernel level

| Component | Role |
|---|---|
| `orchestrator_v7.py` | Brain, calibration, generation loop, replay filters, trainer |
| `input_box.py` | Sole output owner; arbitration; applied-label feedback |
| `feed.py` | Zero-copy frame feed (obs-vkcapture dmabuf mmap) |
| `state.py` | Fail-soft game-state reader (HP / EXP / funds via /proc, read-only) |
| `yorha_gui.py` | YoRHa terminal: start / sever / resume, live log, recording |
| `gui_control.py` | Compact fallback panel with takeover indicator |
| `stable_play.py` | Pixel-HP fallback play loop (no memory reads) |
| `game_cmd.sh` | Launches the game with the capture layer enabled |

## Learning loop

1. Calibrate HP/EXP addresses by watching /proc/<pid>/mem change during play
   (bounded scan; failure is non-fatal — reward is masked until a lock).
2. Play a 90 s generation at 60 Hz; record self-play and human takeovers separately.
3. Filter: positive-future-reward frames and telegraph frames kept; teaching
   protected at higher weight; un-warned damage up-weighted.
4. Retrain (15 epochs, bf16, channels-last), validate, save the best checkpoint.
5. Next generation starts from the new checkpoint. Repeat.

## Current limitations (honest list)

- HP calibration needs a hit inside the probe window; without it the agent still
  plays and records, but HP reward stays masked.
- The experimental background "dreamer" trainer is disabled in this snapshot
  (its tensor path was broken); learning happens between generations.
- The hazard head starts cold; reflex dodges emerge after real telegraph data.
- SEVER mid-generation loses the in-flight generation's replay (completed
  generations and all teaching files on disk are safe).
- Checkpoints (*.pt) and replay data (*.npz) are not included.

## Requirements

- Linux with loadable uinput module; sudo rights (modprobe/rmmod/pkill)
- Python 3.14 + numpy, opencv-python, evdev, torch (CUDA build), python3-tk
- NVIDIA GPU (6 GB class tested); KDE Plasma on Wayland
- gpu-screen-recorder (KMS capture) and obs-vkcapture for the game
- NieR:Automata (single-player, offline)

## Quickstart

1. Launch the game with the capture layer: `bash game_cmd.sh`, load a save.
2. `sudo -v` (cache credentials) or `export ZAFARAYLA_SUDO_PASS=...`
3. `python3 yorha_gui.py` -> START AGENT.
4. Grab WASD/mouse any time to teach; hands off 2 s to hand control back.
5. SEVER = emergency stop. RESUME reloads uinput and restarts.

All machine-specific values resolve from `$HOME` at runtime; the audio monitor
name and panel geometry are constants near the top of each file — adjust yours.

## Safety and scope

- Synthetic input goes only through uinput; physical devices are never grabbed.
- Game memory is read, never written, for reward calibration.
- Single-player, offline use only.
- Never commit credentials; the panel reads the sudo password from the environment.

## License

**GNU Affero General Public License v3.0 only (AGPL-3.0-only)**, with additional
attribution terms under section 7 — see `NOTICE` and the headers in every source file.

In plain terms: you are free to use, study, fork and build on this work — including
commercially — on these conditions:

- Derivative works must be licensed under AGPL-3.0-only, with complete source
  offered to recipients (and to network users, if deployed as a service).
- Improvements that are distributed or deployed must be shared back under the
  same license, clearly over this existing work.
- The attribution "Zafarayla — Copyright (C) 2026 VeritySH" and the NOTICE file
  must be preserved in all copies and derivatives.
- Modified versions must be prominently marked as modified, and must not
  misrepresent the origin of the work.

No warranty of any kind. NieR:Automata is a trademark of Square Enix /
PlatinumGames; this is an unofficial fan research project with no affiliation.
Capture via obs-vkcapture; recording via gpu-screen-recorder.
