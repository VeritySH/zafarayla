#!/usr/bin/env python3
# Copyright (C) 2026 VeritySH. Zafarayla - NieR:Automata reflex agent.
# SPDX-License-Identifier: AGPL-3.0-only
# Additional terms under AGPL v3 s.7: preserve this attribution and the NOTICE
# file in all copies and derivatives; mark modified versions clearly.

"""NieR Agent Control Panel - v3: Takeover Indicator + Dreaming State"""
import tkinter as tk
import subprocess
import socket
import json
import os
import signal
import time

class AgentGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("NieR Agent Control")
        self.root.attributes('-topmost', True)
        self.root.geometry("280x420+1640+100")
        self.root.configure(bg="#1e1e1e")
        
        self.orch_pid = None
        self.rec_proc = None
        
        style = {"font": ("Arial", 10, "bold"), "width": 26, "height": 2}
        
        # START
        self.btn_start = tk.Button(root, text="▶ START AGENT", command=self.start_agent, bg="#4CAF50", fg="white", **style)
        self.btn_start.pack(pady=6)
        
        # EMERGENCY SEVER
        self.btn_sever = tk.Button(root, text="🛑 EMERGENCY SEVER", command=self.emergency_sever, bg="#f44336", fg="white", **style)
        self.btn_sever.pack(pady=6)
        
        # RESUME
        self.btn_resume = tk.Button(root, text="↻ RESUME FRESH", command=self.resume_agent, bg="#2196F3", fg="white", **style)
        self.btn_resume.pack(pady=6)
        
        # RECORD
        self.btn_record = tk.Button(root, text="⏺ START RECORDING", command=self.start_record, bg="#FF9800", fg="white", **style)
        self.btn_record.pack(pady=6)
        
        self.btn_stop_rec = tk.Button(root, text="⏹ STOP RECORDING", command=self.stop_record, bg="#9E9E9E", fg="black", state=tk.DISABLED, **style)
        self.btn_stop_rec.pack(pady=6)
        
        # TAKEOVER INDICATOR (The big label for recordings)
        self.mode_label = tk.Label(root, text="MODE: UNKNOWN", font=("Arial", 16, "bold"), fg="#757575", bg="#1e1e1e")
        self.mode_label.pack(pady=10)
        
        self.status = tk.Label(root, text="Status: Idle (Safe)", fg="#4CAF50", bg="#1e1e1e", font=("Arial", 9), wraplength=260)
        self.status.pack(pady=5)
        
        # Draggable
        self.root.bind('<Button-1>', self.start_move)
        self.root.bind('<B1-Motion>', self.do_move)
        
        # Start polling loop
        self.poll_mode()
    
    def start_move(self, event):
        self.x = event.x
        self.y = event.y
    
    def do_move(self, event):
        x = self.root.winfo_pointerx() - self.x
        y = self.root.winfo_pointery() - self.y
        self.root.geometry(f"+{x}+{y}")
    
    def poll_mode(self):
        """Polls the box every 500ms to update the takeover label."""
        if self.orch_pid:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                sock.settimeout(0.2)
                sock.sendto(json.dumps({'cmd': 'query'}).encode(), '/tmp/nier_input.sock')
                data, _ = sock.recvfrom(4096)
                resp = json.loads(data)
                
                # Check if orchestrator is in training/dreaming phase
                try:
                    with open('/tmp/nier_orch.log', 'r') as f:
                        log_tail = f.read()[-500:]
                        if 'DREAMING' in log_tail or 'TRAINING' in log_tail:
                            self.mode_label.config(text="MODE: DREAMING / TRAINING", fg="#9C27B0") # Purple
                            self.root.after(500, self.poll_mode)
                            return
                except: pass
                
                if resp.get('act'):
                    self.mode_label.config(text="MODE: HUMAN CONTROL", fg="#4CAF50") # Green
                else:
                    self.mode_label.config(text="MODE: MACHINE CONTROL", fg="#f44336") # Red
                sock.close()
            except:
                pass
            finally:
                try: sock.close()
                except Exception: pass
        self.root.after(500, self.poll_mode)
    
    def emergency_sever(self):
        self.status.config(text="Status: SEVERED (Inputs Blocked)", fg="#f44336")
        self.mode_label.config(text="MODE: SEVERED", fg="#757575")
        subprocess.run(['sudo', 'rmmod', 'uinput'], stderr=subprocess.DEVNULL)
        subprocess.run(['sudo', 'pkill', '-9', '-f', '[o]rchestrator'], stderr=subprocess.DEVNULL)
        subprocess.run(['sudo', 'pkill', '-9', '-f', '[i]nput_box'], stderr=subprocess.DEVNULL)
        subprocess.run(['sudo', 'rmmod', 'uinput'], stderr=subprocess.DEVNULL)  # retry: holders dead
        self.orch_pid = None
    
    def resume_agent(self):
        self.status.config(text="Status: Reloading kernel...", fg="orange")
        subprocess.run(['sudo', 'modprobe', 'uinput'], stderr=subprocess.DEVNULL)
        time.sleep(1)
        self.start_agent()
    
    def start_agent(self):
        self.status.config(text="Status: Starting...", fg="orange")
        try:
            subprocess.run(['sudo', '-v'], check=True, timeout=5)
            proc = subprocess.Popen(
                ['sudo', '-E', os.path.expanduser('~/.venvs/agent/bin/python'), os.path.expanduser('~/agent/orchestrator_v7.py')],
                stdout=open('/tmp/nier_orch.log', 'w'),
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL
            )
            self.orch_pid = proc.pid
            self.status.config(text=f"Status: Running (PID {self.orch_pid})", fg="#4CAF50")
        except Exception as e:
            self.status.config(text=f"Status: Failed - {e}", fg="#f44336")
    
    def start_record(self):
        if self.rec_proc: return
        self.status.config(text="Status: Recording...", fg="#f44336")
        try:
            self.rec_proc = subprocess.Popen([
                'gpu-screen-recorder', '-w', 'screen', '-f', '30', '-c', 'mp4', '-k', 'h264', '-q', 'high',
                '-a', 'alsa_output.pci-0000_0a_00.6.analog-stereo.monitor', '-o', '/tmp/nier_recording.mp4'
            ])
            self.btn_record.config(state=tk.DISABLED)
            self.btn_stop_rec.config(state=tk.NORMAL)
        except Exception as e:
            self.status.config(text=f"Record failed: {e}", fg="#f44336")
    
    def stop_record(self):
        if not self.rec_proc: return
        self.status.config(text="Status: Saving video...", fg="orange")
        try:
            self.rec_proc.send_signal(signal.SIGINT)
            self.rec_proc.wait(timeout=5)
            self.rec_proc = None
            self.btn_record.config(state=tk.NORMAL)
            self.btn_stop_rec.config(state=tk.DISABLED)
            self.status.config(text="Status: Saved to /tmp/nier_recording.mp4", fg="#4CAF50")
        except Exception as e:
            self.status.config(text=f"Stop failed: {e}", fg="#f44336")

if __name__ == '__main__':
    root = tk.Tk()
    app = AgentGUI(root)
    root.mainloop()
