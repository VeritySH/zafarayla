#!/usr/bin/env python3
# Copyright (C) 2026 VeritySH. Zafarayla - NieR:Automata reflex agent.
# SPDX-License-Identifier: AGPL-3.0-only
# Additional terms under AGPL v3 s.7: preserve this attribution and the NOTICE
# file in all copies and derivatives; mark modified versions clearly.

"""Orchestrate v7: HGR brain + dedicated input box (separate process).
   Box owns the single output channel, arbitrates human+machine per-channel,
   replies with applied actions (post-arbitration labels). Keyboard backend
   default (native mouse, no pad presence). --box runs the box alone."""
import sys, os, time, signal, subprocess, shutil, json, struct, random, glob
import selectors, threading, fcntl, socket
from collections import deque
import numpy as np
import cv2, torch, torch.nn as nn
sys.path.insert(0, os.path.expanduser('~/agent'))
from feed import VkcaptureFeed
from state import StateReader
from evdev import UInput, AbsInfo, InputDevice, list_devices, ecodes as e

DATA=os.path.expanduser('~/agent/data'); OUTDIR=os.path.expanduser('~/agent')
HUMAN_FILES=[f'{DATA}/demo_combat_hires.npz',f'{DATA}/demo_combat_v2.npz']
K=4; CTRL_HZ=60.0; REC_EVERY=2; DURATION=90.0; N_GENS=6; EPOCHS=15; BS=64
W_FUT=30; W_EXP=10.0; MAX_HP_VALUE=2104; ECON_OFFSET=0x81b0
H_HAZ=21; HAZ_TH=0.62; DODGE_CD=0.45; TAKEOVER_IDLE=2.0
POOL_CAP=24000; TEACH_W=4.0; RESIDENT_BYTES=2.0e9
DEV=torch.device('cuda')
BASE_INTENTS=['fwd','back','left','right','light','heavy','lock','pod','interact','dodge']
CAM_INTENTS=['cam_l','cam_r','cam_u','cam_d']
INTENTS=BASE_INTENTS+CAM_INTENTS; DI=INTENTS.index('dodge')
SOCK='/tmp/nier_input.sock'
BACKEND='keyboard'   # 'keyboard' (native mouse, no pad) | 'pad' (instant RT, mouse->stick)

torch.backends.cudnn.benchmark=True
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
torch.set_num_threads(4)

def notify(t,b,ms=4000):
    if shutil.which('notify-send'):
        try: subprocess.run(['notify-send','-a','NieR Agent','-t',str(ms),'-r','994001',t,b],
                            timeout=2,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except Exception: pass
    print(f"[notify] {t}: {b}",flush=True)

# ---------------- shared mappings ----------------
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

def action_to_labels(d):
    lab=np.zeros(14,np.uint8)
    m=[d.get(e.ABS_Y,0)<0,d.get(e.ABS_Y,0)>0,d.get(e.ABS_X,0)<0,d.get(e.ABS_X,0)>0,
       d.get(e.BTN_WEST,0),d.get(e.BTN_NORTH,0),d.get(e.ABS_Z,0)>0,d.get(e.BTN_TR,0),
       d.get(e.BTN_EAST,0),d.get(e.ABS_RZ,0)>0,
       d.get(e.ABS_RX,0)<0,d.get(e.ABS_RX,0)>0,d.get(e.ABS_RY,0)<0,d.get(e.ABS_RY,0)>0]
    for i in range(14): lab[i]=1 if m[i] else 0
    return lab

def labels_to_gamepad(lab):
    d={}
    dy=(-32768 if lab[0] else 0)+(32768 if lab[1] else 0)
    dx=(-32768 if lab[2] else 0)+(32768 if lab[3] else 0)
    if dy: d[e.ABS_Y]=dy
    if dx: d[e.ABS_X]=dx
    cx=(-32768 if lab[10] else 0)+(32768 if lab[11] else 0)
    cy=(-32768 if lab[12] else 0)+(32768 if lab[13] else 0)
    if cx: d[e.ABS_RX]=cx
    if cy: d[e.ABS_RY]=cy
    if lab[4]: d[e.BTN_WEST]=1
    if lab[5]: d[e.BTN_NORTH]=1
    if lab[6]: d[e.ABS_Z]=255
    if lab[7]: d[e.BTN_TR]=1
    if lab[8]: d[e.BTN_EAST]=1
    if lab[9]: d[e.ABS_RZ]=255
    return d

def merge14(machine,human,active):
    if not active: return machine.copy()
    a=machine.copy()
    for i in (0,1,2,3,4,5,6,7,8,10,11,12,13):
        if human[i]: a[i]=1
        elif machine[i] and i in (0,1,2,3,10,11,12,13): a[i]=0  # human owns axis only when pressing
    a[DI]=1 if (machine[DI] or human[DI]) else 0   # dodge: machine always authoritative
    return a

# ================= THE BOX (dedicated process) =================
class Box:
    def __init__(self):
        self.lock=threading.Lock()
        self.human=np.zeros(14,np.uint8); self.machine=np.zeros(14,np.uint8)
        self.applied=np.zeros(14,np.uint8); self.active=False
        self.last_human=0.0; self.last_machine=0.0
        self.keys=set(); self.axes={}; self._tap={}; self.dodge_until=0.0
        self.sel=selectors.DefaultSelector(); self.devs={}
        self._stop=threading.Event(); self.sched=[]; self.prev=np.zeros(14,np.uint8)
        self.last_dodge=0.0; self.held_keys=set()
        self._scan()
        if BACKEND=='keyboard':
            self.ui=UInput({e.EV_KEY:list(set(KB_OUT.values()))},name='agent-kb',bustype=e.BUS_USB)
        else:
            self.ui=UInput(PAD_CAP,name='agent-pad',bustype=e.BUS_USB,vendor=0x045e,product=0x028e)
        self.pad_state={}
        threading.Thread(target=self._read,daemon=True).start()
        threading.Thread(target=self._out,daemon=True).start()
        threading.Thread(target=self._sock,daemon=True).start()
    def _scan(self):
        for p in list_devices():
            if p in self.devs: continue
            try: d=InputDevice(p)
            except OSError: continue
            if d.name in ('agent-kb','agent-pad'): d.close(); continue
            caps=d.capabilities(); ks=set(caps.get(e.EV_KEY,[]))
            is_kb=bool(ks&{e.KEY_W,e.KEY_SPACE}); is_pad=bool(ks&{e.BTN_SOUTH,e.BTN_WEST})
            is_mouse=e.EV_REL in caps
            if not (is_kb or is_pad or is_mouse): d.close(); continue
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
                                if ev.code in TAP_KEYS:
                                    if now-self._tap.get(ev.code,0)<0.25: self.dodge_until=now+0.12
                                    self._tap[ev.code]=now
                            elif ev.value==0: self.keys.discard(ev.code)
                        elif ev.type==e.EV_ABS:
                            self.axes[ev.code]=ev.value
                            if abs(ev.value)>8000 or ev.code in (e.ABS_Z,e.ABS_RZ): self.last_human=now
                        elif ev.type==e.EV_REL: self.last_human=now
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
        self.human=h; self.active=(now-self.last_human)<TAKEOVER_IDLE
    def _emit_key(self,key,val):
        self.ui.write(e.EV_KEY,key,val); self.ui.syn()
    def _dodge_synth(self,now):
        # free direction: prefer machine move, else back,left,right,fwd not held
        order=[1,2,3,0]
        for i in (0,1,2,3):
            if self.machine[i] and not self.human[i]: order=[i]+order; break
        pick=None
        for i in order:
            key=KB_OUT[i]
            if key not in self.held_keys and not self.human[i]: pick=key; break
        if pick is None: pick=KB_OUT[1]
        t=now
        self.sched += [(t,pick,1),(t+0.03,pick,0),(t+0.065,pick,1),(t+0.095,pick,0)]
    def _out(self):
        next_t=time.monotonic()
        while not self._stop.is_set():
            now=time.monotonic()
            with self.lock:
                m=self.machine if (now-self.last_machine)<0.5 else np.zeros(14,np.uint8)
                a=merge14(m,self.human,self.active)
                self.applied=a; human=self.human.copy(); active=self.active
            if BACKEND=='keyboard':
                # held channels
                want={KB_OUT[i] for i in HELD if a[i]}
                for key in want-self.held_keys: self._emit_key(key,1)
                for key in self.held_keys-want: self._emit_key(key,0)
                self.held_keys=want
                # pulse attacks on rising edge
                for i in PULSE:
                    if a[i] and not self.prev[i]:
                        key=KB_OUT[i]; self.sched += [(now,key,1),(now+0.06,key,0)]
                # dodge edge
                if a[DI] and not self.prev[DI] and now-self.last_dodge>DODGE_CD:
                    self._dodge_synth(now); self.last_dodge=now
                due=[s for s in self.sched if s[0]<=now]
                self.sched=[s for s in self.sched if s[0]>now]
                for _,key,val in due: self._emit_key(key,val)
            else:
                d=labels_to_gamepad(a); dirty=False
                for b in BUTTONS:
                    v=1 if d.get(b,0) else 0
                    if self.pad_state.get(b)!=v: self.ui.write(e.EV_KEY,b,v); self.pad_state[b]=v; dirty=True
                for ax in AXES:
                    v=int(d.get(ax,0))
                    if self.pad_state.get(ax)!=v: self.ui.write(e.EV_ABS,ax,v); self.pad_state[ax]=v; dirty=True
                if dirty: self.ui.syn()
            self.prev=a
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
            if req.get('cmd')=='release':
                with self.lock: self.machine=np.zeros(14,np.uint8); self.last_machine=0
                continue
            m=np.array(req.get('m',[0]*14),np.uint8)
            with self.lock: self.machine=m; self.last_machine=time.monotonic()
            with self.lock: a=self.applied.tolist(); act=self.active; h=self.human.tolist()
            try: srv.sendto(json.dumps({'a':a,'act':act,'h':h}).encode(),addr)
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

class BoxClient:
    """Pad+Monitor compatible client. apply() returns applied evdev dict."""
    def __init__(self):
        self.cli=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        self.cli.settimeout(0.05)
        self.addr=f'/tmp/nier_cli_{os.getpid()}.sock'
        try: os.unlink(self.addr)
        except OSError: pass
        self.cli.bind(self.addr)
        self._cache=(False,np.zeros(14,np.uint8))
        subprocess.run(['pkill','-f','input_box.py'],stderr=subprocess.DEVNULL)
        subprocess.run(['pkill','-f','orchestrator_v7.py --box'],stderr=subprocess.DEVNULL)
        time.sleep(0.3)
        self.logpath=f'/tmp/nier_box_{os.getpid()}.log'
        try: lf=open(self.logpath,'w')
        except OSError: lf=subprocess.DEVNULL; self.logpath=None
        self._spawn=subprocess.Popen([sys.executable,os.path.expanduser('~/agent/input_box.py')],
                                     stdout=lf,stderr=subprocess.STDOUT)
        if self.logpath: print(f"[box] log: {self.logpath}",flush=True)
        t0=time.monotonic()
        while not self._ping() and time.monotonic()-t0<10: time.sleep(0.1)
        if not self._ping():
            try: log=open(self.logpath).read()[-2000:] if self.logpath else '(log disabled)'
            except Exception: log='(no log)'
            raise RuntimeError("input box failed to start; log tail: " + log)
    def _ping(self):
        try:
            self.cli.sendto(json.dumps({'m':[0]*14}).encode(),SOCK)
            d,_=self.cli.recvfrom(4096); r=json.loads(d)
            self._cache=(bool(r['act']),np.array(r['h'],np.uint8)); return True
        except Exception: return False
    def apply(self,d):
        m=action_to_labels(d).tolist()
        try:
            self.cli.sendto(json.dumps({'m':m}).encode(),SOCK)
            data,_=self.cli.recvfrom(4096); r=json.loads(data)
            self._cache=(bool(r['act']),np.array(r['h'],np.uint8))
            return labels_to_gamepad(np.array(r['a'],np.uint8))
        except Exception:
            return d
    def state(self): return self._cache
    def stop(self): pass
    def close(self):
        try: self.cli.sendto(json.dumps({'cmd':'release'}).encode(),SOCK)
        except Exception: pass
        self.cli.close()
        try: os.unlink(self.addr)
        except OSError: pass
        if self._spawn: self._spawn.terminate()

# ================= brain (HGR, unchanged from v6) =================
class ReflexNetV6(nn.Module):
    def __init__(self,in_ch=12,n_out=14):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(in_ch,16,3,stride=2,padding=1),nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU(),nn.Conv2d(32,64,3,stride=2,padding=1),nn.ReLU())
        self.pool=nn.AdaptiveAvgPool2d((8,12))
        self.trunk=nn.Sequential(nn.Flatten(),nn.Dropout(0.2),nn.Linear(64*8*12,128),nn.ReLU(),nn.Dropout(0.1))
        self.act=nn.Linear(128,n_out); self.hazard=nn.Linear(128,1); self.value=nn.Linear(128,1)
    def forward(self,z):
        t=self.trunk(self.pool(self.conv(z)))
        return self.act(t),self.hazard(t).squeeze(-1),self.value(t).squeeze(-1)

def _migrate(msd,sd,n_old):
    for k,v in sd.items():
        if k.startswith(('conv.','trunk.','hazard.','value.')): msd[k]=v
        elif k.startswith('head.2.'): msd['trunk.'+k[len('head.'):]]=v
        elif k=='head.5.weight': msd['act.weight'][:n_old]=v
        elif k=='head.5.bias': msd['act.bias'][:n_old]=v
        elif k=='act.weight': msd['act.weight'][:min(n_old,msd['act.weight'].shape[0])]=v[:min(n_old,msd['act.weight'].shape[0])]
        elif k=='act.bias': msd['act.bias'][:min(n_old,msd['act.bias'].shape[0])]=v[:min(n_old,msd['act.bias'].shape[0])]
    return msd

class Agent:
    def __init__(self,ckpt_path,device='cuda'):
        ckpt=torch.load(ckpt_path,map_location=device,weights_only=False)
        old=[str(x) for x in ckpt['intents']]; cfg=ckpt['config']
        self.intents=INTENTS; self.K=int(cfg['stack']); self.H=int(cfg['in_h']); self.W=int(cfg['in_w'])
        self.model=ReflexNetV6(int(cfg['in_ch']),14).to(device)
        msd=self.model.state_dict(); nn.init.constant_(msd['hazard.bias'],-2.2)
        msd=_migrate(msd,ckpt['model'],len(old)); self.model.load_state_dict(msd)
        self.model.eval().to(memory_format=torch.channels_last)
        self.device=device; self.hist=deque(maxlen=self.K)
        self.buf=torch.empty((1,self.K*3,self.H,self.W),dtype=torch.uint8,device=device)
        print(f"[agent] loaded {ckpt_path} ({len(old)}->14 acts, hazard ready)",flush=True)
    def reset_history(self): self.hist.clear()
    def predict(self,frame):
        small=cv2.resize(frame,(self.W,self.H),interpolation=cv2.INTER_AREA)[:,:,:3].copy()
        self.hist.append(small)
        while len(self.hist)<self.K: self.hist.appendleft(small)
        stack=np.ascontiguousarray(np.stack(list(self.hist)[::-1],axis=0))
        x=np.transpose(stack,(0,3,1,2)).reshape(1,self.K*3,self.H,self.W)
        self.buf.copy_(torch.from_numpy(x))
        xf=self.buf.float().div_(255.0).to(memory_format=torch.channels_last)
        with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
            a,h,v=self.model(xf)
            return torch.sigmoid(a)[0].float().cpu().numpy(),float(torch.sigmoid(h)[0].float().cpu()),float(v[0].float().cpu()),small

THRESH={'fwd':0.5,'back':0.5,'left':0.5,'right':0.55,'light':0.55,'heavy':0.55,'lock':0.4,
        'pod':0.5,'interact':1.0,'dodge':0.75,'cam_l':0.5,'cam_r':0.5,'cam_u':0.5,'cam_d':0.5}
def probs_to_gamepad(p,intents):
    p={n:float(v) for n,v in zip(intents,p)}; th=THRESH; d={}
    dy=(-32768 if p['fwd']>th['fwd'] else 0)+(32768 if p['back']>th['back'] else 0)
    dx=(-32768 if p['left']>th['left'] else 0)+(32768 if p['right']>th['right'] else 0)
    if dy:d[e.ABS_Y]=dy
    if dx:d[e.ABS_X]=dx
    cx=(-32768 if p['cam_l']>th['cam_l'] else 0)+(32768 if p['cam_r']>th['cam_r'] else 0)
    cy=(-32768 if p['cam_u']>th['cam_u'] else 0)+(32768 if p['cam_d']>th['cam_d'] else 0)
    if cx:d[e.ABS_RX]=cx
    if cy:d[e.ABS_RY]=cy
    if p['light']>th['light']:d[e.BTN_WEST]=1
    if p['heavy']>th['heavy']:d[e.BTN_NORTH]=1
    if p['dodge']>th['dodge']:d[e.ABS_RZ]=255
    if p['lock']>th['lock']:d[e.ABS_Z]=255
    if p['pod']>th['pod']:d[e.BTN_TR]=1
    if p['interact']>th['interact']:d[e.BTN_EAST]=1
    return d

def get_pid():
    try: out=subprocess.check_output(['pgrep','-f','NieRAutomata.exe']).decode().split()
    except Exception: return None
    return int(out[0]) if out else None
def read_i32(pid,addr):
    with open(f'/proc/{pid}/mem','rb') as m: m.seek(addr); return struct.unpack('<i',m.read(4))[0]
def hp_plausible(st): return (100<=st.get('max_hp',0)<=10000) and (0<=st.get('hp',0)<=st.get('max_hp',0))
def econ_plausible(st): return (1000<=st.get('exp',0)<=10000000) and (10000<=st.get('funds',0)<=500000000)
def _rw_regions(pid):
    r=[]
    with open(f'/proc/{pid}/maps') as f:
        for line in f:
            p=line.split()
            if len(p)<2 or not p[1].startswith('rw'): continue
            s,en=[int(x,16) for x in p[0].split('-')]
            if en-s>=4096: r.append((s,en-s))
    return r

def _scan_regions(pid,tag,budget=10.0,max_mb=96):
    # Wall-clock bounded: a full Wine scan takes minutes and blocks ALL input.
    regs=_rw_regions(pid); t=time.monotonic(); t_end=t+budget
    for i,(st,sz) in enumerate(regs):
        n=time.monotonic()
        if n>=t_end:
            print(f"[{tag}] scan budget {budget:.0f}s hit at {i+1}/{len(regs)} - partial candidates",flush=True)
            return
        if sz>max_mb*1024*1024: continue
        if n-t>4: print(f"[{tag}] scan {i+1}/{len(regs)} ({sz>>20}MB)",flush=True); t=n
        yield st,sz
def _hp_pair_live(pid,a,mx):
    try:
        v=read_i32(pid,a); m=read_i32(pid,mx)
        return m==MAX_HP_VALUE and 0<=v<=m
    except Exception: return False
def _hp_cache(pid):
    try: raw=[tuple(x) for x in json.load(open(f'/tmp/hp_cands_{pid}.json'))]
    except Exception: return []
    live=[q for q in raw if _hp_pair_live(pid,q[0],q[1])]
    print(f"[cal-hp] cache {len(raw)} -> live {len(live)}",flush=True)
    return live
def _econ_live(pid,ea):
    try: return 5000<=read_i32(pid,ea)<=200000
    except Exception: return False
def _econ_cache(pid):
    try: raw=[tuple(x) for x in json.load(open(f'/tmp/econ_cands_{pid}.json'))]
    except Exception: return []
    live=[c for c in raw if _econ_live(pid,c[1])]
    print(f"[cal-econ] cache {len(raw)} -> live {len(live)}",flush=True)
    return live
def cal_policy(t,probs,intents):
    """Proactive combat-seeking for calibration: advance + lock held + attack
       cadence; 3s stop-window every 12s so enemies land the hit we must observe;
       0.4s sweep taps to clear walls. Deterministic, no invented signals."""
    d=probs_to_gamepad(probs,intents)
    d[e.ABS_Z]=255; d[e.BTN_TR]=1
    if (t%12.0)>=9.0:
        d.pop(e.ABS_Y,None); d.pop(e.ABS_X,None)
        if (t%0.7)<0.10: d[e.BTN_WEST]=1
    else:
        d[e.ABS_Y]=-32768
        if (t%6.0)<0.4: d[e.ABS_X]=32768 if (int(t//6.0)%2) else -32768
        else: d.pop(e.ABS_X,None)
        if (t%1.2)<0.10: d[e.BTN_WEST]=1
    return d
def calibrate_hp(agent,pad,feed,pid,timeout=25.0,monitor=None):
    pairs=_hp_cache(pid)
    with open(f'/proc/{pid}/mem','rb') as m:
        for start,sz in (_scan_regions(pid,'cal-hp') if not pairs else []):
            try: m.seek(start); buf=m.read(sz)
            except Exception: continue
            if len(buf)!=sz: continue
            a=np.frombuffer(buf,dtype=np.int32)
            for j in np.where(a==MAX_HP_VALUE)[0]:
                j=int(j)
                if j>0 and 1<=int(a[j-1])<=MAX_HP_VALUE: pairs.append((start+(j-1)*4,start+j*4))
    pairs=list(dict.fromkeys(pairs))
    if pairs: json.dump([list(x) for x in pairs],open(f'/tmp/hp_cands_{pid}.json','w'))
    print(f"[cal-hp] candidates: {len(pairs)}",flush=True)
    if not pairs: return None
    try: before={a:read_i32(pid,a) for a,_ in pairs}
    except Exception: return None  # unreadable candidates
    t0=time.monotonic(); found=None; prev_cal=None; static_since=0.0; warned=False
    while time.monotonic()-t0<timeout:
        frame=feed.latest()
        if frame is None: time.sleep(0.01); continue
        now=time.monotonic()
        if monitor is not None and monitor.state()[0]: pad.apply({})
        else:
            probs,haz,val,small=agent.predict(frame)
            d=cal_policy(now-t0,probs,agent.intents)
            pad.apply(d)
            df=-1.0
            if prev_cal is not None:
                df=float(np.abs(small.astype(np.int16)-prev_cal.astype(np.int16)).mean())
            prev_cal=small
            if df<0.15:
                if static_since==0.0: static_since=now
            else: static_since=0.0
            if static_since and now-static_since>8.0 and not warned:
                notify("FOCUS?","screen static while agent moves - Alt-Tab to NieR",8000); warned=True
        if False:  # [debug off]
            try:
                dv = read_i32(pid, pairs[0][0])
                dm = read_i32(pid, pairs[0][1])
                print(f"[cal-hp] DEBUG: current_val={dv} max_val={dm} start_val={before[pairs[0][0]]}", flush=True)
            except: pass
        for a,mx in pairs:
            try: v=read_i32(pid,a); mn=read_i32(pid,mx)
            except Exception: continue
            if mn==MAX_HP_VALUE and 1<=(before[a]-v)<=MAX_HP_VALUE: found=(a,mx,before[a],v); break
        if found: break
        time.sleep(0.05)
    if not found: print("[cal-hp] no drop observed",flush=True); return None
    a,mx,old,new=found; print(f"[cal-hp] FOUND HP={hex(a)} MAX={hex(mx)} {old}->{new}",flush=True)
    return a,mx
def calibrate_econ(agent,pad,feed,pid,timeout=25.0,monitor=None):
    cands=_econ_cache(pid)
    with open(f'/proc/{pid}/mem','rb') as m:
        for start,sz in (_scan_regions(pid,'cal-econ') if not cands else []):
            try: m.seek(start); buf=m.read(sz)
            except Exception: continue
            if len(buf)!=sz: continue
            a=np.frombuffer(buf,dtype=np.int32)
            for fi in np.where((a>=500000)&(a<=5000000))[0]:
                fa=start+int(fi)*4; ea=fa+ECON_OFFSET
                if ea+4>start+sz: continue
                try: m.seek(ea); ev=struct.unpack('<i',m.read(4))[0]
                except Exception: continue
                if 5000<=ev<=200000: cands.append((fa,ea,int(a[fi]),ev))
    cands=list(dict.fromkeys(cands))
    if cands: json.dump([list(x) for x in cands],open(f'/tmp/econ_cands_{pid}.json','w'))
    print(f"[cal-econ] candidates: {len(cands)}",flush=True)
    if not cands: return None
    before={ea:ev for _,ea,_,ev in cands}
    t0=time.monotonic(); found=None; prev_cal=None; static_since=0.0; warned=False
    while time.monotonic()-t0<timeout:
        frame=feed.latest()
        if frame is None: time.sleep(0.01); continue
        now=time.monotonic()
        if monitor is not None and monitor.state()[0]: pad.apply({})
        else:
            probs,haz,val,small=agent.predict(frame)
            d=cal_policy(now-t0,probs,agent.intents)
            pad.apply(d)
            df=-1.0
            if prev_cal is not None:
                df=float(np.abs(small.astype(np.int16)-prev_cal.astype(np.int16)).mean())
            prev_cal=small
            if df<0.15:
                if static_since==0.0: static_since=now
            else: static_since=0.0
            if static_since and now-static_since>8.0 and not warned:
                notify("FOCUS?","screen static while agent moves - Alt-Tab to NieR",8000); warned=True
        for fa,ea,fv,ev in cands:
            try: v=read_i32(pid,ea)
            except Exception: continue
            if v>before[ea] and 5<=(v-before[ea])<=100:
                time.sleep(0.2)
                try: v2=read_i32(pid,ea)
                except Exception: continue
                if v2>=v: found=(fa,ea,before[ea],v2); break
        if found: break
        time.sleep(0.05)
    if not found: print("[cal-econ] no EXP increase",flush=True); return None
    fa,ea,old,new=found; print(f"[cal-econ] FOUND FUNDS={hex(fa)} EXP={hex(ea)} {old}->{new}",flush=True)
    return fa,ea

def _pad_labels(l):
    l=np.asarray(l)
    if l.shape[1]==14: return l.astype(np.uint8)
    out=np.zeros((len(l),14),np.uint8); out[:,:l.shape[1]]=l; return out
hf_all,hl_all=[],[]
for f in HUMAN_FILES:
    d=np.load(f); hf_all.append(d['frames']); hl_all.append(_pad_labels(d['labels']))
hf=np.concatenate(hf_all); hl=np.concatenate(hl_all)
print(f"human: {len(hf)} frames",flush=True)
pool_chunks=[(hf,hl,np.ones(len(hf),np.float32),True,np.zeros(len(hf),np.uint8),
              np.zeros(len(hf),np.float32),np.zeros(len(hf),np.uint8),np.zeros(len(hf),np.uint8))]
def _static_mask(sf):
    if len(sf)<2: return np.ones(len(sf),bool)
    diff=np.abs(sf[1:].astype(np.int16)-sf[:-1].astype(np.int16)).mean(axis=(1,2,3))
    keep=np.ones(len(sf),bool); keep[1:]=diff>0.25; return keep
def _pool_trim():
    tot=sum(len(c[0]) for c in pool_chunks)
    while tot>POOL_CAP:
        v=next((i for i,c in enumerate(pool_chunks) if not c[3]),None)
        if v is None: break
        tot-=len(pool_chunks.pop(v)[0])
def _sliding_any(ev,win,past=False):
    n=len(ev); out=np.zeros(n,bool); c=np.concatenate(([0],np.cumsum(ev,dtype=np.int64)))
    for i in range(n):
        lo,hi=(max(0,i-win),i+1) if past else (i+1,min(n,i+1+win))
        out[i]=(c[hi]-c[lo])>0
    return out
def add_selfplay(path,teach=False):
    if not os.path.exists(path): return 0
    s=np.load(path); sf=s['frames']; sl=_pad_labels(s['labels']); sr=s['reward']; n=len(sf)
    if n==0: return 0
    keep=_static_mask(sf); hp=s['hp'] if 'hp' in s else None; exp=s['exp'] if 'exp' in s else None
    haz=np.zeros(n,np.uint8); vmask=np.zeros(n,np.uint8); hmask=np.zeros(n,np.uint8)
    fut=np.zeros(n,np.float32); c=np.concatenate(([0],np.cumsum(sr,dtype=np.float64)))
    for i in range(n): fut[i]=c[min(i+W_FUT,n)]-c[i]
    vt=np.clip(fut/40.0,-4.0,4.0).astype(np.float32); credit=np.zeros(n,np.float32)
    if hp is not None:
        valid=hp>=0; keep &= ~(valid&(hp==0))
        drops=np.zeros(n,bool); drops[1:]=valid[1:]&valid[:-1]&(hp[1:]<hp[:-1])
        haz=_sliding_any(drops,H_HAZ).astype(np.uint8); haz[~valid]=0
        hmask=valid.astype(np.uint8); vmask=valid.astype(np.uint8)
        ctx_d=_sliding_any(drops,90,past=True); ctx_e=np.zeros(n,bool)
        if exp is not None:
            gains=np.zeros(n,bool); gains[1:]=(exp[1:]>exp[:-1])&(exp[:-1]>=0)
            ctx_e=_sliding_any(gains,150,past=True)
        clean=~_sliding_any(drops,W_FUT)
        ds=(sl[:,DI]>0)&(ctx_d|ctx_e)&clean&valid; credit[ds]=2.0
    fut_adj=fut+credit
    if teach:
        keep &= (sl.sum(1)>0); w=np.full(int(keep.sum()),TEACH_W,np.float32)
    else:
        keep &= (fut_adj>0)|(haz==1)
        w=np.clip(fut_adj[keep]/40.0,0.5,4.0).astype(np.float32)
        hk=haz[keep]==1; w[hk]=np.maximum(w[hk],1.0)
        missed=hk&(sl[keep][:,DI]==0); w[missed]*=1.5
    cnt=int(keep.sum())
    if cnt:
        pool_chunks.append((sf[keep],sl[keep],w,teach,haz[keep],vt[keep],hmask[keep],vmask[keep])); _pool_trim()
    return cnt

def train_next(prev_state,save_path):
    F=np.concatenate([c[0] for c in pool_chunks]); L=np.concatenate([c[1] for c in pool_chunks])
    W=np.concatenate([c[2] for c in pool_chunks]); HZ=np.concatenate([c[4] for c in pool_chunks])
    VT=np.concatenate([c[5] for c in pool_chunks]); HM=np.concatenate([c[6] for c in pool_chunks])
    VM=np.concatenate([c[7] for c in pool_chunks])
    seg=np.concatenate([np.full(len(c[0]),i,np.int32) for i,c in enumerate(pool_chunks)])
    N=len(F); print(f"[train] N={N} haz+={int(HZ.sum())}",flush=True)
    y=torch.from_numpy(L).float().to(DEV); hz=torch.from_numpy(HZ).float().to(DEV)
    vt=torch.from_numpy(VT).float().to(DEV); hm=torch.from_numpy(HM).float().to(DEV); vm=torch.from_numpy(VM).float().to(DEV)
    rng=np.random.RandomState(0); perm=rng.permutation(N); n_val=int(0.15*N)
    val_idx,tr_idx=perm[:n_val],perm[n_val:]
    posc=y[tr_idx].sum(0); negc=len(tr_idx)-posc
    pw=torch.sqrt(negc/posc.clamp(min=1)).clamp(1.0,15.0)
    for name in ('dodge','lock','heavy','light'):
        i=INTENTS.index(name); pw[i]=torch.clamp(pw[i]*1.5,max=15.0)
    hp_pos=hz[tr_idx].sum().clamp(min=1); hpw=torch.sqrt((len(tr_idx)-hp_pos)/hp_pos).clamp(1.0,20.0)
    base_w=W[tr_idx].astype(np.float64).copy()
    for name,bonus in (('dodge',6.0),('lock',6.0),('heavy',4.0),('light',3.0)):
        base_w+=bonus*L[tr_idx,INTENTS.index(name)]
    base_w+=2.0*HZ[tr_idx]; base_w=np.clip(base_w,0.1,None); probs_w=base_w/base_w.sum()
    Ft=torch.from_numpy(F)
    if Ft.nbytes<=RESIDENT_BYTES: Ft=Ft.to(DEV); resident=True
    else:
        try: Ft=Ft.pin_memory()
        except Exception: pass
        resident=False
    seg_t=torch.from_numpy(seg); koff=torch.arange(K)
    def make_batch(idx):
        idx=torch.as_tensor(idx,dtype=torch.long); idxm=idx[:,None]-koff[None,:]
        bad=(seg_t[idxm.clamp(min=0)]!=seg_t[idx][:,None])|(idxm<0)
        idxm=torch.where(bad,idx[:,None],idxm)
        xb=Ft[idxm.to(Ft.device)]
        if not resident: xb=xb.to(DEV,non_blocking=True)
        xb=xb.permute(0,1,4,2,3).reshape(len(idx),K*3,180,320).float().div_(255.0)
        return xb.to(memory_format=torch.channels_last),y[idx],hz[idx],vt[idx],hm[idx],vm[idx]
    model=ReflexNetV6(12,14).to(DEV).to(memory_format=torch.channels_last)
    if prev_state is not None: model.load_state_dict(prev_state)
    train_model=model
    try:
        _cand=torch.compile(model,dynamic=False)
        with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
            _probe=torch.zeros(2,K*3,180,320,device=DEV).to(memory_format=torch.channels_last)
            _cand(_probe)
        train_model=_cand
        print("[train] torch.compile active",flush=True)
    except Exception as _ex:
        print(f"[train] compile unavailable ({type(_ex).__name__}) - eager mode",flush=True)
        try: torch._dynamo.reset()
        except Exception: pass
    act_loss=nn.BCEWithLogitsLoss(pos_weight=pw.to(DEV),reduction='none')
    haz_loss=nn.BCEWithLogitsLoss(pos_weight=hpw.to(DEV),reduction='none')
    opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    val_sub=val_idx[:2048]; best=float('inf'); best_sd=None
    for ep in range(EPOCHS):
        model.train()
        local=np.random.choice(len(tr_idx),size=len(tr_idx),replace=True,p=probs_w)
        idx_epoch=tr_idx[local]; tot=0.0
        for i in range(0,len(idx_epoch),BS):
            idx=idx_epoch[i:i+BS]; xb,yb,hzb,vtb,hmb,vmb=make_batch(idx)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                a,h,v=train_model(xb)
                la=act_loss(a,yb).mean(1).mean()
                lh=(haz_loss(h,hzb)*hmb).sum()/hmb.sum().clamp(min=1)
                lv=(nn.functional.smooth_l1_loss(v,vtb,reduction='none')*vmb).sum()/vmb.sum().clamp(min=1)
                loss=la+0.7*lh+0.3*lv
            loss.backward(); opt.step(); tot+=loss.item()*len(idx)
        sched.step(); model.eval(); vtot=0.0; vn=0
        with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(val_sub),BS):
                xb,yb,hzb,vtb,hmb,vmb=make_batch(val_sub[i:i+BS])
                a,h,v=train_model(xb)
                l=act_loss(a,yb).mean()+0.7*(haz_loss(h,hzb)*hmb).sum()/hmb.sum().clamp(min=1)
                vtot+=l.item()*len(xb); vn+=len(xb)
        vl=vtot/max(vn,1)
        if vl<best: best=vl; best_sd={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if (ep+1)%5==0: print(f"    ep {ep+1}/{EPOCHS} train={tot/len(idx_epoch):.3f} val={vl:.4f}",flush=True)
    torch.save({'model':best_sd,'intents':INTENTS,'config':{'in_h':180,'in_w':320,'in_ch':12,'stack':4,'arch':'v6'}},save_path)
    print(f"[train] saved {save_path} (best val={best:.4f})",flush=True)

class DreamerThread:
    """Ultra-fast background trainer. Instant learning from corrections."""
    def __init__(self, agent, device='cuda'):
        self.agent = agent
        self.device = device
        self.buffer = []
        self.lock = threading.Lock()
        self.running = True
        self.train_count = 0
        self.last_save = time.monotonic()
        
        # Load persisted buffer (long-term memory)
        try:
            import pickle
            with open('/tmp/dreamer_buffer.pkl', 'rb') as f:
                self.buffer = pickle.load(f)
                print(f"[DREAMER] Loaded {len(self.buffer)} frames from long-term memory", flush=True)
        except:
            pass
        
        self.thread = threading.Thread(target=self._dream_loop, daemon=True)
        self.thread.start()
    
    def push(self, frame, action, reward, hazard, dhp, dexp, in_combat):
        """Enhanced reward shaping for all combat behaviors."""
        # INSTANT LEARNING: Ultra-aggressive weights
        weight = 1.0
        
        # DODGE LEARNING: Perfect dodge = massive reward
        if hazard > 0.6 and action[9] == 1 and dhp == 0:  # dodged and survived
            weight = 10.0
            print(f"[REWARD] Perfect dodge! hazard={hazard:.2f}", flush=True)
        
        # ATTACK LEARNING: Dealt damage while in combat
        elif dexp > 0 and in_combat:
            weight = 3.0
            print(f"[REWARD] Attack landed! exp+{dexp}", flush=True)
        
        # LOCK/AIM LEARNING: Hazard detected + lock held + attack
        elif hazard > 0.4 and action[6] == 1 and action[4] == 1:  # lock + attack
            weight = 2.5
            print(f"[REWARD] Lock-on attack! hazard={hazard:.2f}", flush=True)
        
        # STUPID DAMAGE: Took damage when no threat
        elif dhp < 0 and hazard < 0.3:
            weight = 0.05  # Heavily penalize
            print(f"[PENALTY] Stupid damage! hazard={hazard:.2f}", flush=True)
        
        # SURVIVAL: No damage during combat
        elif dhp == 0 and in_combat:
            weight = 1.5
        
        # DAMAGE DURING THREAT: Mild penalty
        elif dhp < 0 and hazard > 0.5:
            weight = 0.5
        
        with self.lock:
            self.buffer.append((frame, action, reward, hazard, weight))
            if len(self.buffer) > 3000:
                self.buffer.pop(0)
            
            # IMMEDIATE SAVE: Write buffer to disk every frame (zero loss)
            try:
                import pickle
                with open('/tmp/dreamer_buffer.pkl', 'wb') as f:
                    pickle.dump(self.buffer, f)
            except:
                pass
    
    def _dream_loop(self):
        """Ultra-fast continuous training. 0.3s interval = instant learning."""
        import torch.optim as optim
        optimizer = optim.Adam(self.agent.model.parameters(), lr=5e-4)  # Higher LR for faster learning
        
        while self.running:
            time.sleep(0.3)  # Train every 0.3 seconds (instant!)
            with self.lock:
                if len(self.buffer) < 32:  # Smaller batch for faster updates
                    continue
                # Sample batch
                batch = random.sample(self.buffer, min(32, len(self.buffer)))
                frames = torch.stack([torch.tensor(b[0], device=self.device, dtype=torch.float32) for b in batch])
                actions = torch.stack([torch.tensor(b[1], device=self.device, dtype=torch.float32) for b in batch])
                rewards = torch.tensor([b[2] for b in batch], device=self.device, dtype=torch.float32)
                weights = torch.tensor([b[4] for b in batch], device=self.device, dtype=torch.float32)
            
            # Forward pass
            probs, haz_pred, val = self.agent.model(frames)
            
            # Weighted loss
            action_indices = actions.argmax(dim=1)
            log_probs = torch.log(probs.gather(1, action_indices.unsqueeze(1)).squeeze() + 1e-8)
            loss = -(log_probs * rewards * weights).mean()
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.model.parameters(), max_norm=0.5)  # Tighter clip
            optimizer.step()
            
            self.train_count += 1
            
            # IMMEDIATE SAVE: Write model + buffer after every training step (zero loss)
            try:
                import pickle
                with open('/tmp/dreamer_buffer.pkl', 'wb') as f:
                    pickle.dump(self.buffer, f)
                torch.save({'model':self.agent.model.state_dict(),'intents':INTENTS,'config':{'in_h':self.agent.H,'in_w':self.agent.W,'in_ch':self.agent.K*3,'stack':self.agent.K,'arch':'v6'}}, f'{OUTDIR}/reflex_dreamer_latest.pt')
            except:
                pass
            
            if self.train_count % 10 == 0:
                print(f"[DREAMER] Train #{self.train_count} | Buffer: {len(self.buffer)} | Loss: {loss.item():.4f}", flush=True)
    
    def stop(self):
        self.running = False
        # FINAL SAVE: Ensure nothing is lost on shutdown
        try:
            import pickle
            with self.lock:
                with open('/tmp/dreamer_buffer.pkl', 'wb') as f:
                    pickle.dump(self.buffer, f)
                torch.save({'model':self.agent.model.state_dict(),'intents':INTENTS,'config':{'in_h':self.agent.H,'in_w':self.agent.W,'in_ch':self.agent.K*3,'stack':self.agent.K,'arch':'v6'}}, f'{OUTDIR}/reflex_dreamer_latest.pt')
            print(f"[DREAMER] Final save: {len(self.buffer)} frames preserved", flush=True)
        except Exception as e:
            print(f"[DREAMER] Final save failed: {e}", flush=True)

def play_generation(agent,pad,feed,reader,gen,monitor):
    path=f'{DATA}/selfplay_auto_{gen}.npz'; teach_path=f'{DATA}/teach_auto_{gen}.npz'
    frames_list,labels_list,probs_list=[],[],[]
    hp_list,exp_list,t_list,rew_list=[],[],[],[]
    tf_list,tl_list,thp_list,texp_list,trew_list=[],[],[],[],[]
    st=reader.read_all(); prev_hp=st['hp']; prev_exp=st['exp']; prev_valid=hp_plausible(st)
    t0=time.monotonic(); next_t=t0; step=0
    was_dead=False; total_lost=total_exp=0; total_reward=0.0
    agent.reset_history()
    last_change=time.monotonic(); last_progress=time.monotonic(); last_provoke=0.0
    prev_small=None; dead_since=0.0; shared=False
    last_dodge=0.0; last_dmg=0.0; last_exp_t=0.0
    haz_hist=deque(maxlen=H_HAZ); haz_cross=0.0; reactions=[]
    dodges=reflex_dodges=dmg_events=missed=0
    while time.monotonic()-t0<DURATION:
        frame=feed.latest()
        if frame is None: time.sleep(0.002); continue
        now=time.monotonic()
        human_active,hlab=monitor.state()
        if human_active!=shared:
            shared=human_active
            print(f"  {'SHARED CONTROL' if shared else 'FULL AGENT'} t={now-t0:.1f}s",flush=True)
        do_rec=(step%REC_EVERY==0)
        if do_rec:
            st=reader.read_all(); hp=st['hp']; exp=st['exp']
            hp_valid=hp_plausible(st); econ_ok=econ_plausible(st); dead=hp_valid and hp<=0
            dhp=(hp-prev_hp) if (hp_valid and prev_valid) else 0
            dexp=(exp-prev_exp) if econ_ok else 0
            reward=(-max(0,-dhp))+max(0,dexp)*W_EXP
            if dhp<0:
                total_lost+=-dhp; last_dmg=now; dmg_events+=1
                if not any(h>HAZ_TH for h in haz_hist): missed+=1
            if dexp>0: total_exp+=dexp; last_exp_t=now
            if dexp!=0 or dhp!=0: last_progress=now
            total_reward+=reward
        else:
            hp_valid=prev_valid; dead=was_dead; dhp=dexp=0; reward=0.0
        if dead:
            pad.apply({}); probs=np.zeros(14,np.float32); haz=0.0; small=None; prev_small=None
            if not was_dead: dead_since=now; print(f"  DEAD t={now-t0:.1f}s",flush=True)
            was_dead=True
            if now-dead_since<30.0 and now-last_change>3.0:
                pad.apply({e.BTN_SOUTH:1}); time.sleep(0.05)
                pad.apply({e.BTN_EAST:1}); time.sleep(0.05); pad.apply({}); last_change=time.monotonic()
        else:
            if was_dead: agent.reset_history(); was_dead=False; print("  RESPAWN",flush=True)
            probs,haz,val,small=agent.predict(frame); haz_hist.append(haz)
            if haz>HAZ_TH and haz_cross==0.0: haz_cross=now
            if haz<=HAZ_TH: haz_cross=0.0
            d=probs_to_gamepad(probs,agent.intents)
            in_combat=(now-last_dmg<5.0) or (now-last_exp_t<5.0)
            if haz>HAZ_TH and in_combat and now-last_dodge>DODGE_CD:
                d[e.ABS_RZ]=255; reflex_dodges+=1
                if haz_cross: reactions.append(now-haz_cross); haz_cross=0.0
            if d.get(e.ABS_RZ,0): last_dodge=now; dodges+=1
            d=pad.apply(d)                      # box arbitrates + outputs; returns applied
            if prev_small is not None:
                diff=float(np.abs(small.astype(np.int16)-prev_small.astype(np.int16)).mean())
                if diff>0.5: last_change=now
            prev_small=small
            if not shared:
                if (now-last_progress>15.0) and (now-last_provoke>15.0):
                    print(f"  AUTO-PROVOKE t={now-t0:.1f}s",flush=True)
                    pad.apply({e.BTN_WEST:1}); time.sleep(0.1); pad.apply({}); last_provoke=now; last_progress=now
                if now-last_change>8.0:
                    print(f"  STUCK-ESCAPE t={now-t0:.1f}s",flush=True)
                    pad.apply({e.ABS_Y:32768}); time.sleep(0.6)
                    pad.apply({e.ABS_Y:0,e.ABS_X:(-32768 if random.random()<0.5 else 32768)}); time.sleep(0.4)
                    pad.apply({}); last_change=now
        # Push to dreamer for continuous training (harsh filters applied inside)
        if hasattr(play_generation, 'dreamer') and small is not None and not dead:
            pass  # [dreamer off] push
        
        if do_rec and small is not None and not dead:
            lab=action_to_labels(d)             # post-arbitration, from box
            if shared:
                tf_list.append(small); tl_list.append(lab)
                thp_list.append(hp if hp_valid else -1); texp_list.append(exp if econ_ok else -1); trew_list.append(reward)
            else:
                frames_list.append(small); labels_list.append(lab); probs_list.append(probs.astype(np.float16))
                hp_list.append(hp if hp_valid else -1); exp_list.append(exp if econ_ok else -1)
                t_list.append(now-t0); rew_list.append(reward)
        if do_rec: prev_hp=hp; prev_exp=exp; prev_valid=hp_valid
        step+=1; next_t+=1.0/CTRL_HZ
        s=next_t-time.monotonic()
        if s>0.001: time.sleep(s-0.0005)
        while time.monotonic()<next_t: pass
        if next_t<time.monotonic()-0.1: next_t=time.monotonic()
    pad.apply({})
    if frames_list:
        np.savez_compressed(path,frames=np.stack(frames_list),labels=np.stack(labels_list),
            probs=np.stack(probs_list),hp=np.array(hp_list,np.int32),exp=np.array(exp_list,np.int32),
            t=np.array(t_list,np.float32),reward=np.array(rew_list,np.float32),intents=np.array(INTENTS))
    if tf_list:
        np.savez_compressed(teach_path,frames=np.stack(tf_list),labels=np.stack(tl_list),
            hp=np.array(thp_list,np.int32),exp=np.array(texp_list,np.int32),
            reward=np.array(trew_list,np.float32),intents=np.array(INTENTS))
    rt=float(np.mean(reactions)) if reactions else -1.0
    stats={'steps':step,'hp_lost':total_lost,'exp_gained':total_exp,'reward':total_reward,
           'dodges':dodges,'reflex_dodges':reflex_dodges,'damage_events':dmg_events,
           'missed_telegraphs':missed,'reflex_latency_ms':round(rt*1000,1),'taught':len(tf_list)}
    print(f"[gen {gen}] {stats}",flush=True)
    return stats,path,teach_path

def main():
    print("=== ORCHESTRATOR v7 (HGR + input box) ===",flush=True)
    lockf=open('/tmp/nier_agent.lock','w')
    try: fcntl.flock(lockf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError: notify("ALREADY RUNNING","second orchestrator blocked"); return
    pid=get_pid()
    if pid is None: notify("NO GAME","Start NieR first"); return
    print(f"[init] PID={pid}",flush=True)
    for p in [f'{DATA}/selfplay_v5b.npz',f'{DATA}/selfplay_v6.npz',f'{DATA}/selfplay_auto_7.npz',
              f'{DATA}/selfplay_auto_8.npz',f'{DATA}/selfplay_auto_9.npz']:
        print(f"seeded {add_selfplay(p)} from {p.split('/')[-1]}",flush=True)
    for p in sorted(glob.glob(f'{DATA}/teach_auto_*.npz'))[-3:]:
        print(f"seeded teach {add_selfplay(p,teach=True)} from {p.split('/')[-1]}",flush=True)
    # Load dreamer's latest if exists (long-term memory)
    dreamer_path = f'{OUTDIR}/reflex_dreamer_latest.pt'
    def _dreamer_ckpt_ok(p):
        try:
            c=torch.load(p,map_location='cpu',weights_only=False)
            ok=isinstance(c,dict) and all(k in c for k in ('model','intents','config'))
            if not ok: print(f"[INIT] REJECT {p}: raw state_dict / missing keys - falling back to reflex_v7",flush=True)
            return ok
        except Exception as ex:
            print(f"[INIT] REJECT {p}: {ex} - falling back to reflex_v7",flush=True); return False
    if os.path.exists(dreamer_path) and _dreamer_ckpt_ok(dreamer_path):
        agent = Agent(dreamer_path)
        print(f"[INIT] Loaded dreamer's latest model (long-term memory)", flush=True)
    else:
        agent=Agent(f'{OUTDIR}/reflex_v7.pt')
    pass  # [dreamer off] banner
    pass  # [dreamer disabled] dreamer = DreamerThread(agent, device='cuda')
    pass  # [dreamer disabled] play_generation.dreamer = dreamer  # Attach to function for access
    subprocess.run(['pkill','-f','run_feed.py'],stderr=subprocess.DEVNULL); time.sleep(1)
    feed=VkcaptureFeed(poll_hz=185,verbose=True).start()
    notify("v7 ready","Dedicated input box: you move, it dodges. Mouse stays native.")
    t_wait=time.monotonic()
    while feed.latest() is None and time.monotonic()-t_wait<120: time.sleep(0.05)
    pad=None; reader=None
    try:
        if feed.latest() is None: notify("NO CAPTURE","abort - Alt+Enter in game"); return
        pad=BoxClient(); monitor=pad; time.sleep(0.3)
        cfg={}
        try: cfg=json.load(open('/tmp/addr_session.json'))
        except Exception: pass
        hp_addr=mx_addr=exp_addr=funds_addr=0
        if cfg.get('pid')==pid:
            try:
                hp_addr=int(cfg['hp'],16); mx_addr=int(cfg['max_hp'],16)
                if not hp_plausible({'hp':read_i32(pid,hp_addr),'max_hp':read_i32(pid,mx_addr)}): hp_addr=mx_addr=0
                else: print("[init] reused HP",flush=True)
            except Exception: hp_addr=mx_addr=0
            try:
                if cfg.get('exp') and cfg.get('funds'):
                    exp_addr=int(cfg['exp'],16); funds_addr=int(cfg['funds'],16)
                    if not econ_plausible({'exp':read_i32(pid,exp_addr),'funds':read_i32(pid,funds_addr)}): exp_addr=funds_addr=0
                    else: print("[init] reused econ",flush=True)
            except Exception: exp_addr=funds_addr=0
        if not hp_addr:
            notify("HP calibrate","fight or let agent play...",5000)
            r=calibrate_hp(agent,pad,feed,pid,monitor=monitor)
            if r: hp_addr,mx_addr=r; notify("HP OK",hex(hp_addr),3000)
            else: notify("HP cal FAILED","be in gameplay with enemies",8000)  # non-fatal: play on, retry next gen
        if not exp_addr:
            notify("Econ calibrate","observe a kill...",5000)
            r=calibrate_econ(agent,pad,feed,pid,monitor=monitor)
            if r: funds_addr,exp_addr=r; notify("Econ OK",f"EXP@{hex(exp_addr)}",3000)
            else: notify("Econ SKIP","HP-only reward",5000)
        cfg={'pid':pid,'hp':hex(hp_addr),'max_hp':hex(mx_addr)}
        if exp_addr: cfg['exp']=hex(exp_addr); cfg['funds']=hex(funds_addr)
        json.dump(cfg,open('/tmp/addr_session.json','w'),indent=1)
        reader=StateReader(pid=pid); reader.hp_addr=hp_addr; reader.max_hp_addr=mx_addr
        if exp_addr: reader.exp_addr=exp_addr; reader.funds_addr=funds_addr
        for gen in range(10,10+N_GENS):
            if get_pid()!=pid: notify("GAME RESTARTED","aborting",8000); return
            if not hp_plausible(reader.read_all()):
                r=calibrate_hp(agent,pad,feed,pid,monitor=monitor)
                if r: reader.hp_addr,reader.max_hp_addr=r
                else: notify("recal failed","play on (HP masked)",5000)  # non-fatal: play on, retry next gen
            notify(f"GEN {gen} START",f"play {int(DURATION)}s @60Hz",3000)
            stats,sp,tp=play_generation(agent,pad,feed,reader,gen,monitor)
            c=add_selfplay(sp); ct=add_selfplay(tp,teach=True)
            print(f"pool += {c} (teach +{ct})",flush=True)
            notify(f"GEN {gen} PLAY DONE",f"EXP+{stats['exp_gained']} HP-{stats['hp_lost']} "
                   f"reflex={stats['reflex_dodges']} missed={stats['missed_telegraphs']} lat={stats['reflex_latency_ms']}ms",6000)
            new_path=f'{OUTDIR}/reflex_auto_{gen}.pt'
            train_next(agent.model.state_dict(),new_path); agent=Agent(new_path)
            notify(f"GEN {gen} COMPLETE",os.path.basename(new_path),4000)
        notify("ORCHESTRATOR DONE",f"{N_GENS} generations",8000); print("=== DONE ===",flush=True)
    finally:
        if 'dreamer' in locals(): pass  # [dreamer off] stop
        if pad: pad.close()
        if reader: reader.close()
        feed.close()


if __name__=='__main__':
    if '--box' in sys.argv:
        bl=open('/tmp/nier_box.lock','w')
        try: fcntl.flock(bl,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError: print("box already running",flush=True); sys.exit(0)
        box=Box()
        def _bs(s,f): box.stop(); sys.exit(0)
        for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,_bs)
        print(f"[box] backend={BACKEND} sock={SOCK}",flush=True)
        while True: time.sleep(1)
    else:
        def _sig(s,f): raise SystemExit
        for sig in (signal.SIGINT,signal.SIGTERM): signal.signal(sig,_sig)
        main()
