# Copyright (C) 2026 VeritySH. Zafarayla - NieR:Automata reflex agent.
# SPDX-License-Identifier: AGPL-3.0-only
# Additional terms under AGPL v3 s.7: preserve this attribution and the NOTICE
# file in all copies and derivatives; mark modified versions clearly.

import os, subprocess, struct, json
_CFG = '/tmp/addr_session.json'
class StateReader:
    def __init__(self, pid=None):
        if not os.path.exists(_CFG):
            raise RuntimeError(f"{_CFG} missing — run rediscover first")
        cfg = json.load(open(_CFG))
        self.hp_addr = int(cfg['hp'], 16)
        self.max_hp_addr = int(cfg['max_hp'], 16)
        self.exp_addr = int(cfg['exp'], 16) if cfg.get('exp') else None
        self.funds_addr = int(cfg['funds'], 16) if cfg.get('funds') else None
        if pid is None:
            out = subprocess.check_output(['pgrep','-f','NieRAutomata.exe']).decode().split()
            if not out: raise RuntimeError("NieR not running")
            pid = int(out[0])
        self.pid = pid
        self.fd = os.open(f'/proc/{pid}/mem', os.O_RDONLY)
    def _r32(self, a):
        try:
            b = os.pread(self.fd, 4, a)
            if len(b) != 4: return -1
            return struct.unpack('<i', b)[0]
        except Exception:
            return -1
    def read(self): return self._r32(self.hp_addr), self._r32(self.max_hp_addr)
    def read_all(self):
        return {'hp': self._r32(self.hp_addr), 'max_hp': self._r32(self.max_hp_addr),
                'exp': self._r32(self.exp_addr) if self.exp_addr else 0,
                'funds': self._r32(self.funds_addr) if self.funds_addr else 0}
    def close(self):
        try: os.close(self.fd)
        except OSError: pass
    def __enter__(self): return self
    def __exit__(self, *a): self.close()
