#!/bin/bash
echo "=== YoRHa Terminal Launching ==="
echo "Cleaning up..."
sudo pkill -9 -f orchestrator_v7 2>/dev/null
sudo pkill -9 -f input_box 2>/dev/null
sudo rm -f /tmp/nier_input.sock /tmp/hp_cands_*.json /tmp/econ_cands_*.json
sudo modprobe uinput 2>/dev/null
sleep 1
echo "Starting YoRHa Terminal..."
$HOME/.venvs/agent/bin/python $HOME/agent/yorha_gui.py
