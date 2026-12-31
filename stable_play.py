#!/usr/bin/env python3
# Copyright (C) 2026 VeritySH. Zafarayla - NieR:Automata reflex agent.
# SPDX-License-Identifier: AGPL-3.0-only
# Additional terms under AGPL v3 s.7: preserve this attribution and the NOTICE
# file in all copies and derivatives; mark modified versions clearly.

"""stable_play.py - Stable play loop. Pixel-based HP, no memory, no ASLR.

Fallback chain:
  HP: HP bar pixels -> recalibrate -> survival-only reward
  Model: reflex_v7 -> script-only (lock+pod) on error
  Feed: vkcapture -> wait/retry forever
"""
import sys, os, time, signal, argparse, json, traceback
from collections import deque
sys.path.insert(0, os.path.expanduser('~/agent'))
import numpy as np
import cv2, torch, torch.nn as nn
from feed import VkcaptureFeed
from evdev import UInput, AbsInfo, ecodes as e

# ===== gamepad =====
PAD_CAP = {
    e.EV_KEY: [e.BTN_SOUTH, e.BTN_EAST, e.BTN_WEST, e.BTN_NORTH,
               e.BTN_START, e.BTN_SELECT, e.BTN_TL, e.BTN_TR,
               e.BTN_THUMBL, e.BTN_THUMBR],
    e.EV_ABS: [
        (e.ABS_X, AbsInfo(0,-32768,32767,0,0,0)),
        (e.ABS_Y, AbsInfo(0,-32768,32767,0,0,0)),
        (e.ABS_RX, AbsInfo(0,-32768,32767,0,0,0)),
        (e.ABS_RY, AbsInfo(0,-32768,32767,0,0,0)),
        (e.ABS_Z, AbsInfo(0,0,255,0,0,0)),
        (e.ABS_RZ, AbsInfo(0,0,255,0,0,0)),
        (e.ABS_HAT0X, AbsInfo(0,-1,1,0,0,0)),
        (e.ABS_HAT0Y, AbsInfo(0,-1,1,0,0,0)),
    ],
}
BUTTONS = list(PAD_CAP[e.EV_KEY]); AXES = [ax for ax,_ in PAD_CAP[e.EV_ABS]]

class Pad:
    def __init__(self):
        self.ui = UInput(PAD_CAP, name='agent-pad', bustype=e.BUS_USB,
                         vendor=0x045e, product=0x028e, version=0x110)
        self.held=set(); self.axis_state={}
    def press(self,b):
        if b not in self.held:
            self.ui.write(e.EV_KEY,b,1); self.ui.syn(); self.held.add(b)
    def release(self,b):
        if b in self.held:
            self.ui.write(e.EV_KEY,b,0); self.ui.syn(); self.held.discard(b)
    def set_axis(self,ax,v):
        if self.axis_state.get(ax)!=v:
            self.ui.write(e.EV_ABS,ax,v); self.ui.syn(); self.axis_state[ax]=v
    def apply(self,d):
        for b in BUTTONS:
            if d.get(b,0): self.press(b)
            else: self.release(b)
        for ax in AXES: self.set_axis(ax,d.get(ax,0))
    def close(self): self.apply({}); self.ui.close()

# ===== HP bar detector (pixel, self-calibrating) =====
class HPBarDetector:
    def __init__(self):
        self.bar = None  # {'y','x0','x1_full'}
        self.fails = 0
    def calibrate(self, frames):
        """Find HP bar: persistent horizontal bright bar in top-left."""
        if len(frames) < 5: return False
        H, W = frames[0].shape[:2]
        top_h, top_w = int(H*0.20), int(W*0.60)
        hits = {}
        for fr in frames:
            g = cv2.cvtColor(fr[:top_h, :top_w], cv2.COLOR_BGR2GRAY)
            b = g > 180
            for y in range(b.shape[0]):
                xs = np.where(b[y])[0]
                if len(xs) < 30: continue
                runs = []
                s = p = xs[0]
                for x in xs[1:]:
                    if x - p > 4: runs.append((s,p)); s = x
                    p = x
                runs.append((s,p))
                x0,x1 = max(runs, key=lambda r: r[1]-r[0])
                if x1 - x0 < 60: continue
                if y not in hits: hits[y] = {'c':0,'x0':[],'x1':[]}
                hits[y]['c'] += 1
                hits[y]['x0'].append(int(x0))
                hits[y]['x1'].append(int(x1))
        if not hits: return False
        n = len(frames)
        persistent = [(y,d) for y,d in hits.items() if d['c'] >= n*0.7]
        if not persistent: return False
        best_y, d = max(persistent, key=lambda t: t[1]['c'])
        if np.std(d['x0']) > 15: return False
        x0 = int(np.median(d['x0']))
        x1_full = int(max(d['x1']))
        if x1_full - x0 < 60: return False
        self.bar = {'y': best_y, 'x0': x0, 'x1_full': x1_full}
        self.fails = 0
        return True
    def measure(self, frame):
        if self.bar is None: return None
        y, x0, x1_full = self.bar['y'], self.bar['x0'], self.bar['x1_full']
        strip = frame[max(0,y-2):y+3, x0:x1_full+1]
        if strip.size == 0: return None
        g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        b = (g > 180).any(axis=0)
        total = x1_full - x0
        if total <= 0: return None
        frac = int(b.sum()) / total
        self.fails = 0
        return float(min(1.0, frac))
    def nudge(self, frame):
        """Extend x1_full if a longer bar is observed (calibration wasn't full HP)."""
        if self.bar is None: return
        y, x0, x1_full = self.bar['y'], self.bar['x0'], self.bar['x1_full']
        H, W = frame.shape[:2]
        strip = frame[max(0,y-2):y+3, x0:min(x0+800, W)]
        if strip.size == 0: return
        g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        xs = np.where((g > 180).any(axis=0))[0]
        if len(xs) == 0: return
        end = x0 + int(xs[-1])
        if end > x1_full:
            self.bar['x1_full'] = end

class ActivityDetector:
    def __init__(self): self.prev = None
    def measure(self, frame):
        H, W = frame.shape[:2]
        c = frame[int(H*0.25):int(H*0.85), int(W*0.20):int(W*0.80)]
        if self.prev is None:
            self.prev = c.copy(); return 0.0
        d = float(np.abs(c.astype(np.int16) - self.prev.astype(np.int16)).mean())
        self.prev = c.copy()
        return d

# ===== model =====
class ReflexNetV5(nn.Module):
    def __init__(self, in_ch=12, n_out=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch,16,3,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(32,64,3,stride=2,padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d((8,12))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(64*8*12,128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128,n_out))
    def forward(self,z): return self.head(self.pool(self.conv(z)))

THRESH = {'fwd':0.5,'back':0.5,'left':0.5,'right':0.55,'light':0.55,'heavy':0.55,
          'lock':0.4,'pod':0.5,'interact':1.0,'dodge':0.75}

def probs_to_gamepad(p, intents):
    p = {n:float(v) for n,v in zip(intents,p)}; th = THRESH; d = {}
    dy=dx=0
    if p['fwd']>th['fwd']: dy-=32768
    if p['back']>th['back']: dy+=32768
    if p['left']>th['left']: dx-=32768
    if p['right']>th['right']: dx+=32768
    if dy: d[e.ABS_Y]=dy
    if dx: d[e.ABS_X]=dx
    if p['light']>th['light']: d[e.BTN_WEST]=1
    if p['heavy']>th['heavy']: d[e.BTN_NORTH]=1
    if p['dodge']>th['dodge']: d[e.ABS_RZ]=255
    if p['pod']>th['pod']: d[e.BTN_TR]=1
    if p['interact']>th['interact']: d[e.BTN_EAST]=1
    return d

def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cuda', weights_only=False)
    intents = ckpt['intents']; cfg = ckpt['config']
    K = int(cfg['stack']); H = int(cfg['in_h']); W = int(cfg['in_w'])
    model = ReflexNetV5(int(cfg['in_ch']), len(intents)).to('cuda')
    model.load_state_dict(ckpt['model']); model.eval()
    return model, intents, K, H, W

# ===== play loop (importable) =====
def run_play_loop(model, intents, K, H, W, feed, pad, duration, fps,
                  on_step=None, save_path=None):
    """Run play. Returns (frames, labels, rewards, hp_fracs, total_reward)."""
    hp_det = HPBarDetector()
    act_det = ActivityDetector()

    # calibrate HP bar: 10 frames, ~1 second
    calib = []
    t_cal = time.monotonic()
    while len(calib) < 10 and time.monotonic()-t_cal < 5.0:
        fr = feed.latest()
        if fr is None: time.sleep(0.02); continue
        calib.append(fr.copy())
        time.sleep(0.1)
    hp_ok = hp_det.calibrate(calib)
    if hp_ok:
        print(f"[play] HP bar calibrated y={hp_det.bar['y']} x0={hp_det.bar['x0']} x1={hp_det.bar['x1_full']}", flush=True)
    else:
        print("[play] HP bar calibration failed — survival-only", flush=True)

    hist = deque(maxlen=K); prev_small = None
    recent = deque(maxlen=20)
    t0 = time.monotonic(); next_t = t0
    step = 0
    prev_hp = None
    total_reward = 0.0
    last_activity = time.monotonic()
    last_provoke = 0.0
    last_change = time.monotonic()
    was_dead = False

    # buffers for self-play save
    frames_buf, labels_buf, rewards_buf, hp_buf = [], [], [], []

    while time.monotonic()-t0 < duration:
        fr = feed.latest()
        if fr is None:
            time.sleep(0.005); continue

        # perception
        small = cv2.resize(fr, (W,H), interpolation=cv2.INTER_AREA)[:,:,:3].copy()
        hist.append(small)
        while len(hist) < K: hist.appendleft(small)
        stack = np.stack(list(hist)[::-1], axis=0)  # newest-first
        x = np.transpose(stack,(0,3,1,2)).reshape(1,K*3,H,W).astype(np.float32)/255.0

        # inference (fallback: empty dict)
        try:
            with torch.no_grad():
                probs = torch.sigmoid(model(torch.from_numpy(x).to('cuda')))[0].cpu().numpy()
            d = probs_to_gamepad(probs, intents)
            lab = np.array([1 if probs[i] > THRESH.get(intents[i],0.5) else 0
                            for i in range(len(intents))], dtype=np.uint8)
        except Exception as ex:
            print(f"[play] inference error: {ex}", flush=True)
            probs = np.zeros(len(intents), dtype=np.float32)
            d = {}; lab = np.zeros(len(intents), dtype=np.uint8)

        # script rules
        d[e.ABS_Z] = 255   # lock-on
        d[e.BTN_TR] = 1    # pod fire

        # apply
        pad.apply(d)

        # HP measurement
        hp_frac = hp_det.measure(fr) if hp_ok else None
        if hp_ok and hp_frac is None:
            hp_det.fails += 1
            if hp_det.fails > 60:
                recent.append(fr.copy())
                if hp_det.calibrate(list(recent)):
                    print("[play] HP bar recalibrated", flush=True)
                    hp_ok = True
                else:
                    print("[play] HP bar lost — survival-only", flush=True)
                    hp_ok = False
        else:
            if hp_ok and hp_frac is not None:
                hp_det.nudge(fr)
                recent.append(fr.copy())

        # activity
        act = act_det.measure(fr)

        # death detection via HP bar at 0
        dead = hp_frac is not None and hp_frac < 0.01
        if dead:
            if not was_dead:
                print(f"[play] DEAD detected at step {step}", flush=True)
            was_dead = True
            pad.apply({e.BTN_SOUTH:1}); time.sleep(0.05)
            pad.apply({e.BTN_EAST:1}); time.sleep(0.05)
            pad.apply({})
            hist.clear()
        else:
            if was_dead:
                print(f"[play] RESPAWNED", flush=True)
                was_dead = False

        # reward
        reward = 0.0
        if hp_frac is not None and prev_hp is not None and not dead:
            dhp = hp_frac - prev_hp
            if dhp < -0.005:
                reward += dhp * 100.0  # damage penalty
        if not dead:
            reward += 0.05  # survival per step
            if act > 3.0: reward += 0.30
            elif act < 0.5: reward -= 0.10
        else:
            reward -= 20.0  # death penalty
        total_reward += reward

        # stuck / provoke logic
        now = time.monotonic()
        if prev_small is not None:
            diff = float(np.abs(small.astype(np.int16) - prev_small.astype(np.int16)).mean())
            if diff > 0.5: last_change = now
        prev_small = small
        if act > 5.0: last_activity = now

        if not dead:
            if now - last_activity > 15.0 and now - last_provoke > 15.0:
                print(f"[play] AUTO-PROVOKE t={now-t0:.1f}s", flush=True)
                pad.apply({e.BTN_WEST:1}); time.sleep(0.1); pad.apply({})
                last_provoke = now
            if now - last_change > 8.0:
                print(f"[play] STUCK-ESCAPE t={now-t0:.1f}s", flush=True)
                pad.apply({e.ABS_Y:32768}); time.sleep(0.6)
                pad.apply({e.ABS_Y:0, e.ABS_X:(-32768 if np.random.random()<0.5 else 32768)})
                time.sleep(0.4); pad.apply({})
                last_change = now

        # record for self-play
        if not dead:
            frames_buf.append(small); labels_buf.append(lab)
            rewards_buf.append(reward)
            hp_buf.append(hp_frac if hp_frac is not None else -1.0)

        if on_step and step % 30 == 0:
            try: on_step(step, hp_frac, act, total_reward, now-t0)
            except Exception: pass
        if prev_hp is None or hp_frac is not None:
            prev_hp = hp_frac

        step += 1
        next_t += 1.0/fps
        s = next_t - time.monotonic()
        if s > 0: time.sleep(s)

    pad.apply({})
    if save_path and frames_buf:
        np.savez_compressed(save_path,
            frames=np.stack(frames_buf), labels=np.stack(labels_buf),
            reward=np.array(rewards_buf, dtype=np.float32),
            hp_frac=np.array(hp_buf, dtype=np.float32),
            intents=np.array(intents))
        print(f"[play] saved {save_path} ({len(frames_buf)} frames)", flush=True)
    return frames_buf, labels_buf, rewards_buf, hp_buf, total_reward

# ===== CLI =====
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duration', type=float, default=90.0)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--ckpt', default=os.path.expanduser('~/agent/reflex_v7.pt'))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    stop = [False]
    def _sig(s,f): stop[0] = True
    signal.signal(signal.SIGINT,_sig); signal.signal(signal.SIGTERM,_sig)

    print(f"[play] loading {args.ckpt}", flush=True)
    model, intents, K, H, W = load_model(args.ckpt)

    # warmup
    hist = deque(maxlen=K); dummy = np.zeros((H,W,3), dtype=np.uint8)
    for _ in range(10):
        hist.append(dummy)
        x = np.transpose(np.stack(list(hist)[::-1],axis=0),(0,3,1,2)).reshape(1,K*3,H,W).astype(np.float32)/255.0
        with torch.no_grad(): model(torch.from_numpy(x).to('cuda'))

    feed = VkcaptureFeed(poll_hz=185, verbose=True).start()
    print("[play] waiting for frame — Alt-Tab, Alt+Enter once if needed", flush=True)
    t0 = time.monotonic()
    while feed.latest() is None and time.monotonic()-t0 < 120:
        time.sleep(0.05)
    if feed.latest() is None:
        print("[play] no frame — abort"); return

    pad = Pad(); time.sleep(0.3)
    print(f"[play] running @{args.fps}Hz", flush=True)
    def _step(s, hp, act, tot, t):
        hp_s = f"{hp:.2f}" if hp is not None else "n/a"
        print(f"  [{s:4d}] t={t:5.1f}s hp={hp_s} act={act:.1f} sum={tot:+.1f}", flush=True)
    run_play_loop(model, intents, K, H, W, feed, pad, args.duration, args.fps,
                  on_step=_step, save_path=args.out)
    feed.close()

if __name__ == '__main__':
    main()
