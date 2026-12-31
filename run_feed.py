# Copyright (C) 2026 VeritySH. Zafarayla - NieR:Automata reflex agent.
# SPDX-License-Identifier: AGPL-3.0-only
# Additional terms under AGPL v3 s.7: preserve this attribution and the NOTICE
# file in all copies and derivatives; mark modified versions clearly.

import os, sys, time
sys.path.insert(0, os.path.expanduser('~/agent'))
from feed import VkcaptureFeed
f = VkcaptureFeed(poll_hz=185, verbose=True).start()
print("feed daemon up", flush=True)
while True:
    time.sleep(1)
