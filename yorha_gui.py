#!/usr/bin/env python3
# Copyright (C) 2026 VeritySH. Zafarayla - NieR:Automata reflex agent.
# SPDX-License-Identifier: AGPL-3.0-only
# Additional terms under AGPL v3 s.7: preserve this attribution and the NOTICE
# file in all copies and derivatives; mark modified versions clearly.

"""YoRHa Terminal v11 - Clean rewrite with activity monitoring"""
import tkinter as tk
from tkinter import filedialog, messagebox
import subprocess
import socket
import json
import time
import os
import signal
import threading
import queue
from datetime import datetime
import re
import getpass

SUDO_PASS = os.environ.get("ZAFARAYLA_SUDO_PASS", "")  # or run: sudo -v first
SOCK_PATH = '/tmp/nier_input.sock'
GUI_SOCK = f'/tmp/yorha_gui_{os.getpid()}.sock'

def sudo_run(cmd):
    try:
        subprocess.run(['sudo', '-S'] + cmd, input=SUDO_PASS + '\n',
                      capture_output=True, text=True, timeout=5)
    except: pass

class ErrorLogger:
    def __init__(self, max_entries=100):
        self.errors = []
        self.max_entries = max_entries
        self.lock = threading.Lock()
    
    def log(self, error_msg, context=""):
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = {'time': timestamp, 'context': context, 'message': str(error_msg)}
        with self.lock:
            self.errors.insert(0, entry)
            if len(self.errors) > self.max_entries:
                self.errors.pop()
    
    def get_all(self):
        with self.lock:
            return self.errors.copy()
    
    def clear(self):
        with self.lock:
            self.errors.clear()
    
    def export(self, filepath):
        with self.lock:
            with open(filepath, 'w') as f:
                f.write(f"YoRHa Error Log - {datetime.now().isoformat()}\n" + "="*80 + "\n\n")
                for err in self.errors:
                    f.write(f"[{err['time']}] {err['context']}\n  {err['message']}\n\n")

class InteractiveSubTerminal:
    def __init__(self, parent, height=6, prompt="> "):
        self.frame = tk.Frame(parent, bg="#0d0d0d", relief="solid", bd=1, highlightbackground="#333333", highlightthickness=1)
        self.output = tk.Text(self.frame, height=height-2, width=48, font=("Courier", 7), fg="#aaaaaa", bg="#0d0d0d", relief="flat", state=tk.DISABLED, wrap=tk.WORD, highlightthickness=0, bd=0)
        self.output.pack(padx=3, pady=(3, 0), fill="both", expand=True)
        self.output.tag_config('cmd', foreground="#e8d5a0")
        self.output.tag_config('out', foreground="#aaaaaa")
        self.output.tag_config('err', foreground="#c41e3a")
        
        input_frame = tk.Frame(self.frame, bg="#0d0d0d")
        input_frame.pack(padx=3, pady=(0, 3), fill="x")
        self.prompt_label = tk.Label(input_frame, text=prompt, font=("Courier", 7, "bold"), fg="#8b7355", bg="#0d0d0d")
        self.prompt_label.pack(side="left")
        self.input = tk.Entry(input_frame, font=("Courier", 7), fg="#d4c5a0", bg="#0d0d0d", insertbackground="#d4c5a0", relief="flat", highlightthickness=0, bd=0)
        self.input.pack(side="left", fill="x", expand=True)
        self.input.bind('<Return>', self._on_enter)
        self.history, self.history_idx = [], -1
        self.input.bind('<Up>', self._history_up)
        self.input.bind('<Down>', self._history_down)
    
    def _on_enter(self, event):
        cmd = self.input.get().strip()
        if not cmd: return
        self.history.append(cmd)
        self.history_idx = len(self.history)
        self.input.delete(0, tk.END)
        self._append_output(f"$ {cmd}\n", 'cmd')
        threading.Thread(target=self._execute, args=(cmd,), daemon=True).start()
    
    def _execute(self, cmd):
        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
            if result.stdout: self._append_output(result.stdout, 'out')
            if result.stderr: self._append_output(result.stderr, 'err')
            if result.returncode != 0 and not result.stderr: self._append_output(f"[Exit code: {result.returncode}]\n", 'err')
        except Exception as e:
            self._append_output(f"[Error: {e}]\n", 'err')
    
    def _append_output(self, text, tag):
        self.output.config(state=tk.NORMAL)
        self.output.insert(tk.END, text, tag)
        self.output.see(tk.END)
        self.output.config(state=tk.DISABLED)
    
    def _history_up(self, event):
        if self.history and self.history_idx > 0:
            self.history_idx -= 1
            self.input.delete(0, tk.END)
            self.input.insert(0, self.history[self.history_idx])
    
    def _history_down(self, event):
        if self.history_idx < len(self.history) - 1:
            self.history_idx += 1
            self.input.delete(0, tk.END)
            self.input.insert(0, self.history[self.history_idx])
        elif self.history_idx == len(self.history) - 1:
            self.history_idx = len(self.history)
            self.input.delete(0, tk.END)
    
    def pack(self, **kwargs): self.frame.pack(**kwargs)
    def write_status(self, msg, tag='out'): self._append_output(msg + "\n", tag)

class YoRHaGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YoRHa v11 // Terminal")
        self.root.configure(bg="#0a0a0a")
        self.root.geometry("420x950+1520+50")
        self.root.attributes('-topmost', True)
        
        self.orch_pid = None
        self.rec_proc = None
        self.agent_running = False
        self.rec_start_time = None
        self.human_override_active = False
        self.compact_mode = False
        self.original_geometry = None
        self.action_count = 0
        self.last_activity_time = 0
        
        self.error_logger = ErrorLogger()
        self.mode_queue = queue.Queue(maxsize=1)
        self.log_queue = queue.Queue(maxsize=1)
        
        self.bg, self.panel, self.text = "#0a0a0a", "#141414", "#d4c5a0"
        self.accent, self.highlight = "#8b7355", "#e8d5a0"
        self.danger, self.success, self.purple = "#c41e3a", "#4a7c59", "#9b59b6"
        self.dim, self.warning = "#666666", "#ffaa00"
        
        self._build_ui()
        self._start_threads()
        
        self.root.bind('<Button-1>', self._start_move)
        self.root.bind('<B1-Motion>', self._do_move)
        self._update_ui()
        self.error_logger.log("YoRHa Terminal v11 initialized", "SYSTEM")

    def _build_ui(self):
        tk.Label(self.root, text="[ YoRHa // Terminal v11 ]", font=("Courier", 13, "bold"), fg=self.highlight, bg=self.bg).pack(pady=(10, 4))
        tk.Frame(self.root, height=1, bg=self.accent).pack(fill="x", padx=20, pady=(0, 8))
        
        size_frame = tk.Frame(self.root, bg=self.bg)
        size_frame.pack(pady=(0, 4))
        self.btn_small = tk.Button(size_frame, text="[ SMALL ]", command=self._go_compact, font=("Courier", 7, "bold"), fg="#1a1a1a", bg=self.accent, relief="flat", cursor="hand2", width=10, height=1)
        self.btn_small.pack(side="left", padx=2)
        self.btn_big = tk.Button(size_frame, text="[ BIG ]", command=self._go_full, font=("Courier", 7, "bold"), fg=self.accent, bg="#1a1a1a", relief="flat", cursor="hand2", width=10, height=1)
        self.btn_big.pack(side="left", padx=2)
        
        activity_frame = tk.Frame(self.root, bg=self.panel, relief="solid", bd=1, highlightbackground=self.accent, highlightthickness=1)
        activity_frame.pack(pady=4, padx=16, fill="x")
        self.activity_label = tk.Label(activity_frame, text="[ MACHINE IDLE ]", font=("Courier", 12, "bold"), fg=self.dim, bg=self.panel)
        self.activity_label.pack(pady=(10, 4))
        self.conn_label = tk.Label(activity_frame, text="PID: --- | Actions: 0", font=("Courier", 9), fg=self.dim, bg=self.panel)
        self.conn_label.pack(pady=(0, 10))
        
        self.full_content = tk.Frame(self.root, bg=self.bg)
        self.full_content.pack(fill="both", expand=True)
        self._build_full_content()

    def _build_full_content(self):
        self.override_frame = tk.Frame(self.full_content, bg=self.danger, relief="solid", bd=2)
        tk.Label(self.override_frame, text="[!] HUMAN OVERRIDE ACTIVE [!]", font=("Courier", 11, "bold"), fg="#ffffff", bg=self.danger).pack(pady=6, padx=10)
        tk.Label(self.override_frame, text="Agent suspended - manual control", font=("Courier", 8), fg="#ffcccc", bg=self.danger).pack(pady=(0, 6))
        
        self._build_section_header(self.full_content, "[ AGENT CONTROL ]")
        self.btn_start = tk.Button(self.full_content, text="[ START AGENT ]", command=self._on_start, font=("Courier", 10, "bold"), fg=self.success, bg="#1a1a1a", relief="flat", cursor="hand2", width=28, height=1)
        self.btn_start.pack(pady=2)
        self.agent_subterm = InteractiveSubTerminal(self.full_content, height=6, prompt="agent> ")
        self.agent_subterm.pack(pady=(2, 6), padx=20, fill="x")
        
        btn_row = tk.Frame(self.full_content, bg=self.bg)
        btn_row.pack(pady=2)
        self.btn_sever = tk.Button(btn_row, text="[ SEVER ]", command=self._on_sever, font=("Courier", 9, "bold"), fg=self.danger, bg="#1a1a1a", relief="flat", cursor="hand2", width=13, height=1)
        self.btn_sever.pack(side="left", padx=2)
        self.btn_resume = tk.Button(btn_row, text="[ RESUME ]", command=self._on_resume, font=("Courier", 9, "bold"), fg="#5a8a9a", bg="#1a1a1a", relief="flat", cursor="hand2", width=13, height=1)
        self.btn_resume.pack(side="left", padx=2)
        
        self._build_section_header(self.full_content, "[ RECORDING ]")
        self.btn_record = tk.Button(self.full_content, text="[ START RECORDING ]", command=self._on_record, font=("Courier", 10, "bold"), fg=self.accent, bg="#1a1a1a", relief="flat", cursor="hand2", width=28, height=1)
        self.btn_record.pack(pady=2)
        self.btn_stop_rec = tk.Button(self.full_content, text="[ STOP RECORDING ]", command=self._on_stop_rec, font=("Courier", 10, "bold"), fg=self.accent, bg="#1a1a1a", relief="flat", cursor="hand2", state=tk.DISABLED, width=28, height=1)
        self.btn_stop_rec.pack(pady=2)
        self.btn_open_rec = tk.Button(self.full_content, text="[ OPEN RECORDING LOCATION ]", command=self._on_open_rec, font=("Courier", 9, "bold"), fg=self.dim, bg="#1a1a1a", relief="flat", cursor="hand2", width=28, height=1)
        self.btn_open_rec.pack(pady=2)
        self.rec_subterm = InteractiveSubTerminal(self.full_content, height=5, prompt="rec> ")
        self.rec_subterm.pack(pady=(2, 6), padx=20, fill="x")
        
        self._build_section_header(self.full_content, "[ LIVE ORCHESTRATOR LOG ]")
        term_frame = tk.Frame(self.full_content, bg=self.panel, relief="solid", bd=1, highlightbackground=self.accent, highlightthickness=1)
        term_frame.pack(pady=4, padx=16, fill="both", expand=True)
        term_ctrl = tk.Frame(term_frame, bg=self.panel)
        term_ctrl.pack(fill="x", padx=4, pady=(4, 0))
        tk.Button(term_ctrl, text="[ CLEAR ]", command=self._clear_orch_log, font=("Courier", 7, "bold"), fg=self.warning, bg="#1a1a1a", relief="flat", cursor="hand2", width=10, height=1).pack(side="right", padx=2)
        self.terminal = tk.Text(term_frame, height=10, width=48, font=("Courier", 7), fg=self.text, bg="#050505", relief="flat", state=tk.DISABLED, wrap=tk.WORD, highlightthickness=0, bd=0)
        self.terminal.pack(padx=4, pady=4, fill="both", expand=True)
        self.terminal.tag_config('reward', foreground=self.success)
        self.terminal.tag_config('penalty', foreground=self.danger)
        self.terminal.tag_config('dreamer', foreground=self.purple)
        self.terminal.tag_config('info', foreground=self.highlight)
        
        self._build_section_header(self.full_content, "[ ERROR LOG ]")
        err_frame = tk.Frame(self.full_content, bg=self.panel, relief="solid", bd=1, highlightbackground=self.danger, highlightthickness=1)
        err_frame.pack(pady=4, padx=16, fill="both", expand=True)
        err_ctrl = tk.Frame(err_frame, bg=self.panel)
        err_ctrl.pack(fill="x", padx=4, pady=(4, 0))
        tk.Button(err_ctrl, text="[ FLUSH ]", command=self._flush_errors, font=("Courier", 7, "bold"), fg=self.danger, bg="#1a1a1a", relief="flat", cursor="hand2", width=10, height=1).pack(side="right", padx=2)
        tk.Button(err_ctrl, text="[ EXPORT ]", command=self._export_errors, font=("Courier", 7, "bold"), fg=self.accent, bg="#1a1a1a", relief="flat", cursor="hand2", width=10, height=1).pack(side="right", padx=2)
        self.error_display = tk.Text(err_frame, height=8, width=48, font=("Courier", 7), fg=self.danger, bg="#050505", relief="flat", state=tk.DISABLED, wrap=tk.WORD, highlightthickness=0, bd=0)
        self.error_display.pack(padx=4, pady=4, fill="both", expand=True)
        self.error_display.tag_config('timestamp', foreground=self.highlight)
        self.error_display.tag_config('context', foreground=self.warning)
        self.error_display.tag_config('message', foreground=self.danger)
        
        self.status = tk.Label(self.full_content, text="[ READY ]", font=("Courier", 9, "bold"), fg=self.success, bg=self.bg)
        self.status.pack(pady=(6, 10))

    def _build_section_header(self, parent, text):
        frame = tk.Frame(parent, bg=self.bg)
        frame.pack(pady=(8, 2), padx=20, fill="x")
        tk.Frame(frame, height=1, bg=self.accent).pack(side="left", fill="x", expand=True)
        tk.Label(frame, text=" " + text + " ", font=("Courier", 8, "bold"), fg=self.accent, bg=self.bg).pack(side="left", padx=6)
        tk.Frame(frame, height=1, bg=self.accent).pack(side="left", fill="x", expand=True)

    def _start_move(self, event): self.x, self.y = event.x, event.y
    def _do_move(self, event): self.root.geometry(f"+{self.root.winfo_pointerx() - self.x}+{self.root.winfo_pointery() - self.y}")

    def _start_threads(self):
        threading.Thread(target=self._poll_activity_thread, daemon=True).start()
        threading.Thread(target=self._poll_log_thread, daemon=True).start()
        threading.Thread(target=self._monitor_agent, daemon=True).start()
        threading.Thread(target=self._monitor_rec, daemon=True).start()
        threading.Thread(target=self._update_error_display, daemon=True).start()

    def _poll_activity_thread(self):
        """Poll log for [SOURCE] tags from input_box + refresh display."""
        log_pos = 0
        while True:
            # Only count activity when agent is actually running
            if self.agent_running:
                try:
                    with open('/tmp/nier_orch.log', 'r') as f:
                        f.seek(log_pos)
                        new_lines = f.readlines()
                        log_pos = f.tell()
                    
                    for line in new_lines:
                        # Look for source tags from input_box OR orchestrator actions
                        if '[SOURCE]' in line:
                            self.action_count += 1
                            self.last_activity_time = time.time()
                        elif any(kw in line for kw in ['[ACT]', '[ACTION]', '[EXEC]', '[CMD]', '[FIRE]']):
                            self.action_count += 1
                            self.last_activity_time = time.time()
                except FileNotFoundError:
                    pass
                except Exception as e:
                    self.error_logger.log(str(e), "ACTIVITY_POLL")
            
            # Always refresh display (so it updates even with no new activity)
            self._update_activity_display()
            time.sleep(0.3)

    def _update_activity_display(self):
        if self.orch_pid:
            try:
                os.kill(self.orch_pid, 0)
                pid_status = f"PID: {self.orch_pid}"
            except:
                pid_status = "PID: DEAD"
        else:
            pid_status = "PID: ---"
        
        if time.time() - self.last_activity_time < 2.0:
            self.activity_label.config(text="[ MACHINE ACTIVE ]", fg=self.success)
        else:
            self.activity_label.config(text="[ MACHINE IDLE ]", fg=self.dim)
        
        self.conn_label.config(text=f"{pid_status} | Actions: {self.action_count}", fg=self.text)

    def _poll_log_thread(self):
        log_pos = 0
        while True:
            try:
                with open('/tmp/nier_orch.log', 'r') as f:
                    f.seek(log_pos)
                    new_lines = f.readlines()
                    log_pos = f.tell()
                if new_lines:
                    try: self.log_queue.put_nowait(new_lines[-15:])
                    except queue.Full: pass
            except FileNotFoundError: pass
            except Exception as e: self.error_logger.log(str(e), "LOG_TAIL")
            time.sleep(0.8)

    def _monitor_agent(self):
        last_status = None
        while True:
            try:
                if self.orch_pid:
                    try:
                        os.kill(self.orch_pid, 0)
                        status = "RUNNING"
                    except: status = "DEAD"
                    msg = f"PID: {self.orch_pid} | {status}"
                else: msg = "Agent: idle"
                if msg != last_status:
                    self.agent_subterm.write_status(msg, 'out')
                    last_status = msg
            except: pass
            time.sleep(1.0)

    def _monitor_rec(self):
        last_msg = None
        while True:
            try:
                if self.rec_proc and self.rec_start_time:
                    duration = time.time() - self.rec_start_time
                    mins, secs = divmod(int(duration), 60)
                    rp = getattr(self, 'rec_path', '/tmp/nier_rec.mp4'); size = os.path.getsize(rp) / (1024 * 1024) if os.path.exists(rp) else 0
                    msg = f"REC: {mins:02d}:{secs:02d} | {size:.1f} MB | 30fps"
                else: msg = "Recorder: standby"
                if msg != last_msg:
                    self.rec_subterm.write_status(msg, 'out')
                    last_msg = msg
            except: pass
            time.sleep(0.5)

    def _update_error_display(self):
        while True:
            try:
                errors = self.error_logger.get_all()
                self.error_display.config(state=tk.NORMAL)
                self.error_display.delete(1.0, tk.END)
                for err in errors[:20]:
                    self.error_display.insert(tk.END, f"[{err['time']}] ", 'timestamp')
                    self.error_display.insert(tk.END, f"{err['context']}\n", 'context')
                    self.error_display.insert(tk.END, f"  {err['message']}\n\n", 'message')
                self.error_display.config(state=tk.DISABLED)
            except: pass
            time.sleep(0.5)

    def _update_ui(self):
        try:
            lines = self.log_queue.get_nowait()
            self.terminal.config(state=tk.NORMAL)
            self.terminal.delete(1.0, tk.END)
            for line in lines:
                if '[REWARD]' in line: self.terminal.insert(tk.END, line, 'reward')
                elif '[PENALTY]' in line: self.terminal.insert(tk.END, line, 'penalty')
                elif '[DREAMER]' in line: self.terminal.insert(tk.END, line, 'dreamer')
                elif '[cal-hp]' in line or '[init]' in line or '===' in line: self.terminal.insert(tk.END, line, 'info')
                else: self.terminal.insert(tk.END, line)
            self.terminal.config(state=tk.DISABLED)
            self.terminal.see(tk.END)
        except queue.Empty: pass
        self.root.after(100, self._update_ui)

    def _go_compact(self):
        if not self.compact_mode:
            self.original_geometry = self.root.geometry()
            self.compact_mode = True
            self.full_content.pack_forget()
            self.root.geometry("220x180+1520+50")
            self.btn_small.config(fg="#1a1a1a", bg=self.accent)
            self.btn_big.config(fg=self.accent, bg="#1a1a1a")
            self.error_logger.log("Compact mode activated", "UI")

    def _go_full(self):
        if self.compact_mode:
            self.compact_mode = False
            self.full_content.pack(fill="both", expand=True)
            if self.original_geometry:
                self.root.geometry(self.original_geometry)
            self.btn_small.config(fg=self.accent, bg="#1a1a1a")
            self.btn_big.config(fg="#1a1a1a", bg=self.accent)
            self.error_logger.log("Full mode activated", "UI")

    def _clear_orch_log(self):
        self.terminal.config(state=tk.NORMAL)
        self.terminal.delete(1.0, tk.END)
        self.terminal.config(state=tk.DISABLED)
        self.error_logger.log("Orchestrator log cleared", "USER_ACTION")

    def _flush_errors(self):
        self.error_logger.clear()
        self.error_logger.log("Error log flushed", "USER_ACTION")

    def _export_errors(self):
        filepath = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files", "*.txt")], initialfile=f"yorha_errors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        if filepath:
            try:
                self.error_logger.export(filepath)
                messagebox.showinfo("Export Complete", f"Exported to:\n{filepath}")
            except Exception as e:
                messagebox.showerror("Export Failed", str(e))

    def _on_open_rec(self):
        threading.Thread(target=self._open_rec_thread, daemon=True).start()

    def _open_rec_thread(self):
        folder = os.path.expanduser('~/Desktop')
        try:
            os.makedirs(folder, exist_ok=True)
            uid = os.stat(os.path.expanduser('~')).st_uid
            disp = os.environ.get('DISPLAY', ':0')
            base_env = ['env', f'DISPLAY={disp}', f'XDG_RUNTIME_DIR=/run/user/{uid}',
                        f'DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{uid}/bus']
            if os.geteuid() == 0:
                cmds = [['sudo', '-u', getpass.getuser()] + base_env + ['xdg-open', folder],
                        ['sudo', '-u', getpass.getuser()] + base_env + ['gio', 'open', folder],
                        ['xdg-open', folder]]
            else:
                cmds = [['xdg-open', folder], ['gio', 'open', folder]]
            for cmd in cmds:
                try:
                    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    time.sleep(0.5)
                    if p.poll() in (None, 0):
                        self.error_logger.log("Opened folder: " + folder, "OPEN_REC")
                        return
                except FileNotFoundError:
                    continue
            self.error_logger.log("Could not open folder - path: " + folder, "OPEN_REC_ERROR")
            self.root.after(0, lambda: self.status.config(text="[ OPEN FAILED - see ERROR LOG ]", fg=self.danger))
        except Exception as e:
            self.error_logger.log(str(e), "OPEN_REC_ERROR")

    def _update_button_states(self):
        if self.agent_running:
            self.btn_start.config(fg="#1a1a1a", bg=self.success, text="[ AGENT RUNNING ]")
            self.btn_sever.config(state=tk.NORMAL)
            self.btn_resume.config(state=tk.DISABLED)
        else:
            self.btn_start.config(fg=self.success, bg="#1a1a1a", text="[ START AGENT ]")
            self.btn_sever.config(state=tk.DISABLED)
            self.btn_resume.config(state=tk.NORMAL)
        
        if self.rec_proc:
            self.btn_record.config(state=tk.DISABLED)
            self.btn_stop_rec.config(state=tk.NORMAL, fg="#1a1a1a", bg=self.danger, text="[ STOP RECORDING ]")
        else:
            self.btn_record.config(state=tk.NORMAL, fg=self.accent, bg="#1a1a1a", text="[ START RECORDING ]")
            self.btn_stop_rec.config(state=tk.DISABLED, fg=self.accent, bg="#1a1a1a", text="[ STOP RECORDING ]")

    def _on_start(self):
        self.status.config(text="[ STARTING... ]", fg=self.warning)
        self.agent_subterm.write_status("Launching agent...", 'out')
        threading.Thread(target=self._start_agent_thread, daemon=True).start()

    def _start_agent_thread(self):
        try:
            sudo_run(['modprobe', 'uinput'])
            sudo_run(['pkill', '-9', '-f', '[o]rchestrator_v7'])
            sudo_run(['pkill', '-9', '-f', '[i]nput_box'])
            time.sleep(0.5)
            try: os.unlink(SOCK_PATH)
            except: pass
            proc = subprocess.Popen(['sudo', '-S', '-E', os.path.expanduser('~/.venvs/agent/bin/python'), os.path.expanduser('~/agent/orchestrator_v7.py')], stdin=subprocess.PIPE, stdout=open('/tmp/nier_orch.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
            proc.stdin.write((SUDO_PASS + '\n').encode())
            proc.stdin.flush()
            proc.stdin.close()
            self.orch_pid = proc.pid
            self.agent_running = True
            self.action_count = 0
            self.last_activity_time = 0
            self.root.after(0, lambda: self.status.config(text=f"[ RUNNING // PID {self.orch_pid} ]", fg=self.success))
            self.root.after(0, lambda: self.agent_subterm.write_status(f"Started PID {self.orch_pid}", 'out'))
            self.root.after(0, self._update_button_states)
            self.error_logger.log(f"Agent started with PID {self.orch_pid}", "AGENT_START")
        except Exception as e:
            self.error_logger.log(str(e), "AGENT_START_ERROR")
            self.root.after(0, lambda err=e: self.status.config(text=f"[ FAILED: {err} ]", fg=self.danger))

    def _on_sever(self):
        self.status.config(text="[ SEVERING... ]", fg=self.danger)
        threading.Thread(target=self._sever_thread, daemon=True).start()

    def _sever_thread(self):
        try:
            sudo_run(['pkill', '-9', '-f', '[o]rchestrator_v7'])
            sudo_run(['pkill', '-9', '-f', '[i]nput_box'])
            sudo_run(['rmmod', 'uinput'])
            time.sleep(0.5)
            try: os.unlink(SOCK_PATH)
            except: pass
            self.orch_pid = None
            self.agent_running = False
            self.action_count = 0
            self.last_activity_time = 0
            self.root.after(0, lambda: self.status.config(text="[ SEVERED // MEMORY PRESERVED ]", fg=self.text))
            self.root.after(0, lambda: self.agent_subterm.write_status("Agent severed", 'out'))
            self.root.after(0, self._update_button_states)
            self.error_logger.log("Agent severed", "AGENT_SEVER")
        except Exception as e:
            self.error_logger.log(str(e), "AGENT_SEVER_ERROR")

    def _on_resume(self):
        self.status.config(text="[ RESUMING... ]", fg=self.warning)
        threading.Thread(target=self._resume_thread, daemon=True).start()

    def _resume_thread(self):
        try:
            sudo_run(['modprobe', 'uinput'])
            time.sleep(0.5)
            try: os.unlink(SOCK_PATH)
            except: pass
            self._start_agent_thread()
            self.error_logger.log("Agent resumed", "AGENT_RESUME")
        except Exception as e:
            self.error_logger.log(str(e), "AGENT_RESUME_ERROR")

    def _on_record(self):
        if self.rec_proc and self.rec_proc.poll() is None: return
        self.rec_proc = None
        try:
            self.rec_path = '/tmp/nier_rec_' + time.strftime('%Y%m%d_%H%M%S') + '.mp4'
            self.rec_log = open('/tmp/nier_rec_console.log', 'w')
            cmd = ['gpu-screen-recorder', '-w', 'screen', '-f', '30', '-c', 'mp4',
                   '-k', 'h264', '-q', 'high',
                   '-a', 'alsa_output.pci-0000_0a_00.6.analog-stereo.monitor',
                   '-o', self.rec_path]
            self.rec_proc = subprocess.Popen(cmd, stdout=self.rec_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            self.rec_start_time = time.time()
            self._update_button_states()
            self.status.config(text="[ RECORDING ]", fg=self.danger)
            self.error_logger.log("Recording started -> " + self.rec_path, "REC_START")
            threading.Thread(target=self._verify_recorder, args=(self.rec_proc, cmd), daemon=True).start()
        except Exception as e:
            self.rec_proc = None
            self.error_logger.log(str(e), "REC_START_ERROR")
            self.status.config(text=f"[ REC FAILED: {e} ]", fg=self.danger)
            self._update_button_states()

    def _verify_recorder(self, proc, cmd):
        time.sleep(1.5)
        if proc.poll() is None: return
        try: err = open('/tmp/nier_rec_console.log').read()[-400:].strip()
        except Exception: err = 'unknown'
        self.error_logger.log("Recorder died at startup: " + err, "REC_START_ERROR")
        if self.rec_proc is None: return
        if '-a' in cmd:
            try:
                cmd2 = [c for i, c in enumerate(cmd) if c != '-a' and (i == 0 or cmd[i-1] != '-a')]
                self.rec_log = open('/tmp/nier_rec_console.log', 'w')
                p2 = subprocess.Popen(cmd2, stdout=self.rec_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                time.sleep(1.5)
                if p2.poll() is None:
                    self.rec_proc = p2
                    self.rec_start_time = time.time()
                    self.error_logger.log("Audio failed - recording VIDEO ONLY", "REC_FALLBACK")
                    self.root.after(0, lambda: self.status.config(text="[ RECORDING - NO AUDIO ]", fg=self.warning))
                    self.root.after(0, self._update_button_states)
                    return
                err2 = open('/tmp/nier_rec_console.log').read()[-400:].strip()
                self.error_logger.log("Video-only retry also died: " + err2, "REC_START_ERROR")
            except Exception as e:
                self.error_logger.log(str(e), "REC_FALLBACK_ERROR")
        self.rec_proc = None
        self.rec_start_time = None
        self.root.after(0, lambda: self.status.config(text="[ REC FAILED - see ERROR LOG ]", fg=self.danger))
        self.root.after(0, self._update_button_states)

    def _on_stop_rec(self):
        if not self.rec_proc: return
        self.status.config(text="[ SAVING... ]", fg=self.warning)
        threading.Thread(target=self._stop_rec_thread, daemon=True).start()

    def _stop_rec_thread(self):
        proc = self.rec_proc
        path = getattr(self, 'rec_path', '/tmp/nier_rec.mp4')
        try:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    self.error_logger.log("Recorder hung 15s - killed (file may be corrupt)", "REC_STOP_WARN")
        except Exception as e:
            self.error_logger.log(str(e), "REC_STOP_ERROR")
        finally:
            self.rec_proc = None
            self.rec_start_time = None
        import glob as _glob
        candidates = [path] + sorted(_glob.glob('/tmp/nier_rec*.mp4'), key=os.path.getmtime, reverse=True)
        src = next((c for c in candidates if os.path.exists(c) and os.path.getsize(c) > 0), None)
        if src:
            dest_dir = os.path.expanduser('~/Desktop')
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, 'NieR_Agent_' + time.strftime('%Y%m%d_%H%M%S') + '.mp4')
            try:
                import shutil
                shutil.move(src, dest)
                try: shutil.chown(dest, user=getpass.getuser(), group=getpass.getuser())
                except Exception: pass
                self.error_logger.log("Saved: " + dest, "REC_SAVE")
                self.root.after(0, lambda: self.status.config(text="[ SAVED: " + os.path.basename(dest) + " ]", fg=self.success))
            except Exception as e:
                self.error_logger.log("Move failed: " + str(e), "REC_STOP_ERROR")
                self.root.after(0, lambda: self.status.config(text="[ SAVE FAILED - see ERROR LOG ]", fg=self.danger))
        else:
            self.error_logger.log("No recording file found after stop", "REC_STOP_ERROR")
            self.root.after(0, lambda: self.status.config(text="[ NO FILE - see ERROR LOG ]", fg=self.danger))
        self.root.after(0, self._update_button_states)

if __name__ == '__main__':
    import glob
    for f in glob.glob('/tmp/yorha_gui_*.sock'):
        try: os.unlink(f)
        except: pass
    root = tk.Tk()
    app = YoRHaGUI(root)
    root.mainloop()
