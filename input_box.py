#!/usr/bin/env python3
# Copyright (C) 2026 VeritySH. Zafarayla - NieR:Automata reflex agent.
# SPDX-License-Identifier: AGPL-3.0-only
# Additional terms under AGPL v3 s.7: preserve this attribution and the NOTICE
# file in all copies and derivatives; mark modified versions clearly.

"""input_box v2: dedicated input owner. stdlib+numpy+evdev ONLY (no torch/cv2).
Starts <0.5s, ~40MB RAM. Emits machine-owned channels only; human physical
events reach the game natively. Applied labels = merged truth for training."""
import sys, os, time, json, socket, signal, threading, selectors, fcntl
import subprocess
import numpy as np
from evdev import UInput, AbsInfo, InputDevice, list_devices, ecodes as e

CTRL_HZ=60.0; TAKEOVER_IDLE=2.0; DODGE_CD=0.45; DI=9
SOCK='/tmp/nier_input.sock'; BACKEND='keyboard'
KB_OUT={0:e.KEY_W,1:e.KEY_S,2:e.KEY_A,3:e.KEY_D,4:e.KEY_SLASH,5:e.KEY_BACKSLASH,
        6:e.KEY_Q,7:e.KEY_RIGHTSHIFT,8:e.KEY_E,10:e.KEY_LEFT,11:e.KEY_RIGHT,12:e.KEY_UP,13:e.KEY_DOWN}
HELD={0,1,2,3,6,7,10,11,12,13}; PULSE={4,5,8}
KB_IN={e.KEY_W:0,e.KEY_S:1,e.KEY_A:2,e.KEY_D:3,e.KEY_SLASH:4,e.KEY_BACKSLASH:5,
       e.KEY_Q:6,e.KEY_RIGHTSHIFT:7,e.KEY_E:8,e.KEY_LEFT:10,e.KEY_RIGHT:11,e.KEY_UP:12,e.KEY_DOWN:13}
TAP_KEYS={e.KEY_W,e.KEY_S,e.KEY_A,e.KEY_D}
PAD_CAP={e.EV_KEY:[e.BTN_SOUTH,e.BTN_EAST,e.BTN_WEST,e.BTN_NORTH,e.BTN_START,e.BTN_SELECT,
                   e.BTN_TL,e.BTN_TR,e.BTN_THUMBL,e.BTN_THUMBR],
         e.EV_ABS:[(ax,AbsInfo(0,-32768,32767,0,0,0)) for ax in (e.ABS_X,e.ABS_Y,e.ABS_RX,e.ABS_RY)]+
                  [(ax,AbsInfo(0,0,255,0,0,0)) for ax in (e.ABS_Z,e.ABS_RZ)]+
                  [(ax,AbsInfo(0,-1,1,0,0,0)) for ax in (e.ABS_HAT0X,e.ABS_HAT0Y)]}
BUTTONS=list(PAD_CAP[e.EV_KEY]); AXES=[a for a,_ in PAD_CAP[e.EV_ABS]]

def labels_to_gamepad(lab):
    d={}
    dy=(-32768 if lab[0] else 0)+(32768 if lab[1] else 0)
    dx=(-32768 if lab[2] else 0)+(32768 if lab[3] else 0)
    if dy:d[e.ABS_Y]=dy
    if dx:d[e.ABS_X]=dx
    cx=(-32768 if lab[10] else 0)+(32768 if lab[11] else 0)
    cy=(-32768 if lab[12] else 0)+(32768 if lab[13] else 0)
    if cx:d[e.ABS_RX]=cx
    if cy:d[e.ABS_RY]=cy
    if lab[4]:d[e.BTN_WEST]=1
    if lab[5]:d[e.BTN_NORTH]=1
    if lab[6]:d[e.ABS_Z]=255
    if lab[7]:d[e.BTN_TR]=1
    if lab[8]:d[e.BTN_EAST]=1
    if lab[9]:d[e.ABS_RZ]=255
    return d

def merge14(machine,human,own,active):
    if not active: return machine.copy()
    a=machine.copy()
    for i in (0,1,2,3,4,5,6,7,8,10,11,12,13):
        if human[i]: a[i]=1
        elif own[i]: a[i]=0          # human owns channel briefly after release
    a[DI]=1 if (machine[DI] or human[DI]) else 0
    return a

def game_focused():
    """Check if NieR window has focus via xdotool (X11) or swaymsg (Wayland)."""
    try:
        # Try Wayland first (sway/hyprland)
        r = subprocess.run(['swaymsg','-t','get_tree'], capture_output=True, text=True, timeout=0.5)
        if r.returncode == 0 and 'NieRAutomata' in r.stdout:
            import json as j
            tree = j.loads(r.stdout)
            def find_focused(node):
                if node.get('focused'): return 'NieRAutomata' in node.get('name','')
                for c in node.get('nodes',[]): 
                    if find_focused(c): return True
                for c in node.get('floating_nodes',[]): 
                    if find_focused(c): return True
                return False
            return find_focused(tree)
        # Fallback to X11
        r = subprocess.run(['xdotool','getactivewindow','getwindowname'], capture_output=True, text=True, timeout=0.5)
        return 'NieRAutomata' in r.stdout
    except Exception:
        return True  # Fail-open: assume focused if detection fails

_FOCUS_CACHE = [0.0, True]
def _focus_cached():
    now = time.monotonic()
    if now - _FOCUS_CACHE[0] >= 0.25:
        _FOCUS_CACHE[0] = now
        _FOCUS_CACHE[1] = game_focused()
    return _FOCUS_CACHE[1]

class Box:
    def __init__(self):
        self.lock=threading.Lock()
        self.human=np.zeros(14,np.uint8); self.machine=np.zeros(14,np.uint8)
        self.applied=np.zeros(14,np.uint8); self.active=False
        self.last_human=0.0; self.last_machine=0.0
        self.keys=set(); self.axes={}; self._tap={}; self.dodge_until=0.0
        self.last_press={}; self.last_rel={}; self.own=np.zeros(14,np.uint8)
        self.sel=selectors.DefaultSelector(); self.devs={}
        self._stop=threading.Event(); self.sched=[]; self.prev=np.zeros(14,np.uint8)
        self.last_dodge=0.0; self.held_keys=set(); self.pad_state={}
        self.paused=False
        self._scan()
        if BACKEND=='keyboard':
            self.ui=UInput({e.EV_KEY:list(set(KB_OUT.values()))},name='agent-kb',bustype=e.BUS_USB)
        else:
            self.ui=UInput(PAD_CAP,name='agent-pad',bustype=e.BUS_USB,vendor=0x045e,product=0x028e)
        import traceback
        def guard(fn):
            def w():
                try: fn()
                except Exception: traceback.print_exc(); sys.stdout.flush(); os._exit(1)
            return w
        for fn in (self._read,self._out,self._sock):
            threading.Thread(target=guard(fn),daemon=True).start()
    def _scan(self):
        for p in list_devices():
            if p in self.devs: continue
            try: d=InputDevice(p)
            except OSError: continue
            if d.name in ('agent-kb','agent-pad'): d.close(); continue
            caps=d.capabilities(); ks=set(caps.get(e.EV_KEY,[]))
            if not ((ks&{e.KEY_W,e.KEY_SPACE}) or (ks&{e.BTN_SOUTH,e.BTN_WEST}) or e.EV_REL in caps):
                d.close(); continue
            try: self.sel.register(d.fd,selectors.EVENT_READ,d); self.devs[p]=d
            except Exception: d.close()
    def _read(self):
        t_scan=time.monotonic()
        while not self._stop.is_set():
            if time.monotonic()-t_scan>5: self._scan(); t_scan=time.monotonic()
            for k,_ in self.sel.select(0.1):
                try: evs=list(k.data.read())
                except OSError:
                    self.sel.unregister(k.fd); self.devs.pop(k.data.path,None); k.data.close(); continue
                now=time.monotonic()
                with self.lock:
                    for ev in evs:
                        if ev.type==e.EV_KEY:
                            self.last_human=now
                            if ev.value==1:
                                self.keys.add(ev.code)
                                ch=KB_IN.get(ev.code)
                                if ch is not None: self.last_press[ch]=now
                                if ev.code in TAP_KEYS:
                                    if now-self._tap.get(ev.code,0)<0.25: self.dodge_until=now+0.12
                                    self._tap[ev.code]=now
                            elif ev.value==0:
                                self.keys.discard(ev.code)
                                ch=KB_IN.get(ev.code)
                                if ch is not None: self.last_rel[ch]=now
                        elif ev.type==e.EV_ABS:
                            self.axes[ev.code]=ev.value
                            if abs(ev.value)>8000 or ev.code in (e.ABS_Z,e.ABS_RZ): self.last_human=now
                        # mouse motion = native camera; never arbitration input
                    self._human14(now)
    def _human14(self,now):
        h=np.zeros(14,np.uint8); alt=(e.KEY_LEFTALT in self.keys) or (e.KEY_RIGHTALT in self.keys)
        for k,i in KB_IN.items():
            if k in self.keys and not (i>=10 and alt): h[i]=1
        if now<self.dodge_until: h[DI]=1
        ax=self.axes
        if ax.get(e.ABS_Y,0)<-8000:h[0]=1
        if ax.get(e.ABS_Y,0)>8000:h[1]=1
        if ax.get(e.ABS_X,0)<-8000:h[2]=1
        if ax.get(e.ABS_X,0)>8000:h[3]=1
        if e.BTN_WEST in self.keys:h[4]=1
        if e.BTN_NORTH in self.keys:h[5]=1
        if ax.get(e.ABS_Z,0)>100:h[6]=1
        if e.BTN_TR in self.keys:h[7]=1
        if e.BTN_EAST in self.keys:h[8]=1
        if ax.get(e.ABS_RZ,0)>100:h[9]=1
        if ax.get(e.ABS_RX,0)<-8000:h[10]=1
        if ax.get(e.ABS_RX,0)>8000:h[11]=1
        if ax.get(e.ABS_RY,0)<-8000:h[12]=1
        if ax.get(e.ABS_RY,0)>8000:h[13]=1
        self.human=h
        self._refresh(now)
    def _refresh(self,now):
        own=self.human.copy()
        for i,ts in self.last_rel.items():
            if not own[i] and now-ts<0.35: own[i]=1
        self.own=own; self.active=(now-self.last_human)<TAKEOVER_IDLE
    def _emit_key(self,key,val): self.ui.write(e.EV_KEY,key,val); self.ui.syn()
    def _dodge_synth(self,now,h):
        order=[1,2,3,0]
        for i in (0,1,2,3):
            if self.machine[i] and not h[i]: order=[i]+order; break
        pick=None
        for i in order:
            if KB_OUT[i] not in self.held_keys and not h[i]: pick=KB_OUT[i]; break
        if pick is None: pick=KB_OUT[1]
        self.sched += [(now,pick,1),(now+0.03,pick,0),(now+0.065,pick,1),(now+0.095,pick,0)]
    def _out(self):
        next_t=time.monotonic()
        while not self._stop.is_set():
            now=time.monotonic()
            with self.lock:
                self._refresh(now)
                m=self.machine if (now-self.last_machine)<0.5 else np.zeros(14,np.uint8)
                a=merge14(m,self.human,self.own,self.active)
                self.applied=a; h=self.human.copy(); act=self.active
                
            # emit only machine-owned channels; human physical events already in game
            emit=a.copy()
            if act:
                for i in range(14):
                    if h[i]: emit[i]=0
            if BACKEND=='keyboard':
                if self.paused:
                    emit = np.zeros(14, np.uint8)
                if not _focus_cached():
                    emit = np.zeros(14, np.uint8)  # Suppress all output if game not focused
                tap_busy={k for _,k,_ in self.sched}
                want={KB_OUT[i] for i in HELD if emit[i]}
                # never release a virtual hold while human physically holds same key
                want |= ({KB_OUT[i] for i in HELD if h[i]} & self.held_keys)
                want -= tap_busy
                for key in want-self.held_keys: self._emit_key(key,1)
                for key in self.held_keys-want: self._emit_key(key,0)
                self.held_keys=want
                for i in PULSE:
                    if emit[i] and not self.prev[i]:
                        key=KB_OUT[i]; self.sched += [(now,key,1),(now+0.06,key,0)]
                if emit[DI] and not self.prev[DI] and now-self.last_dodge>DODGE_CD:
                    self._dodge_synth(now,h); self.last_dodge=now
                due=[s for s in self.sched if s[0]<=now]
                self.sched=[s for s in self.sched if s[0]>now]
                for _,key,val in due: self._emit_key(key,val)
            else:
                d=labels_to_gamepad(emit); dirty=False
                for b in BUTTONS:
                    v=1 if d.get(b,0) else 0
                    if self.pad_state.get(b)!=v: self.ui.write(e.EV_KEY,b,v); self.pad_state[b]=v; dirty=True
                for ax in AXES:
                    v=int(d.get(ax,0))
                    if self.pad_state.get(ax)!=v: self.ui.write(e.EV_ABS,ax,v); self.pad_state[ax]=v; dirty=True
                if dirty: self.ui.syn()
            self.prev=emit
            next_t+=1.0/CTRL_HZ
            s=next_t-time.monotonic()
            if s>0.001: time.sleep(s-0.0005)
            while time.monotonic()<next_t: pass
            if next_t<time.monotonic()-0.1: next_t=time.monotonic()
    def _sock(self):
        try: os.unlink(SOCK)
        except OSError: pass
        srv=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM); srv.bind(SOCK); srv.settimeout(0.2)
        while not self._stop.is_set():
            try: data,addr=srv.recvfrom(4096)
            except socket.timeout: continue
            except OSError: break
            try: req=json.loads(data)
            except Exception: continue
            if req.get('cmd')=='pause':
                with self.lock:
                    self.paused = not self.paused
                    print(f"[box] {'PAUSED' if self.paused else 'RESUMED'}", flush=True)
                continue
            if req.get('cmd')=='query':
                with self.lock:
                    rep={'a':self.applied.tolist(),'act':self.active,'h':self.human.tolist(),
                         'own':self.own.tolist(),'m':self.machine.tolist(),'v':2,
                         'age_h':round(time.monotonic()-self.last_human,2),
                         'age_m':round(time.monotonic()-self.last_machine,2)}
                try: srv.sendto(json.dumps(rep).encode(),addr)
                except OSError: pass
                continue
            if req.get('cmd')=='release':
                with self.lock: self.machine=np.zeros(14,np.uint8); self.last_machine=0
                continue
            with self.lock:
                self.machine=np.array(req.get('m',[0]*14),np.uint8); self.last_machine=time.monotonic()
                a=self.applied.tolist(); act=self.active; hh=self.human.tolist()
                ow=self.own.tolist()
                ah=round(time.monotonic()-self.last_human,2); am=round(time.monotonic()-self.last_machine,2)
            try: srv.sendto(json.dumps({'a':a,'act':act,'h':hh,'own':ow,'v':2,'age_h':ah,'age_m':am}).encode(),addr)
            except OSError: pass
        srv.close()
    def stop(self):
        self._stop.set(); time.sleep(0.1)
        try:
            if BACKEND=='keyboard':
                for key in list(self.held_keys): self._emit_key(key,0)
            else:
                for b in BUTTONS: self.ui.write(e.EV_KEY,b,0)
                for ax in AXES: self.ui.write(e.EV_ABS,ax,0)
                self.ui.syn()
        except Exception: pass
        self.ui.close()

if __name__=='__main__':
    bl=open('/tmp/nier_box.lock','w')
    got=False
    for _ in range(15):
        try: fcntl.flock(bl,fcntl.LOCK_EX|fcntl.LOCK_NB); got=True; break
        except OSError: time.sleep(0.2)
    if not got: print("box already running",flush=True); sys.exit(0)
    box=Box()
    def _bs(s,f): box.stop(); sys.exit(0)
    for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,_bs)
    print(f"[box] v2 backend={BACKEND} sock={SOCK}",flush=True)
    while True: time.sleep(1)
