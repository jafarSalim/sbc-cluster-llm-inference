#!/usr/bin/env bash
# E1 planner study (~30 s), E2 emulated cluster (~10 min on 2 cores), figures and GIF.
set -e
cd "$(dirname "$0")/.."
python3 experiments/e1_planner.py   | tee results/e1.log
python3 experiments/e2_emulated.py  | tee results/e2.log
python3 figures/make_figures.py
python3 figures/make_gif.py
