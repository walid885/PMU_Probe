# pmu_probe

Diagnostic tool for PMU counter visibility across execution environments.

## Purpose

When a Linux VM runs under a hypervisor (e.g. seL4), hardware performance
counters may be blocked at EL2. This tool systematically probes which
counters are accessible, captures their values during a representative
inference-like workload, and produces a structured JSON report.

The JSON output can be diffed between:
  - Bare Linux (ground truth)
  - Linux inside QEMU
  - Linux inside a seL4 VM (expected: most counters blocked)

## Build

    gcc -O2 -std=gnu99 -o pmu_probe pmu_probe.c

## Run

    sudo sysctl -w kernel.perf_event_paranoid=1
    ./pmu_probe > pmu_report.json

## Visualize

    python3 report.py pmu_report.json

## Connection to Methodology 2 Simulation

The measured values directly calibrate the physics-based simulation
parameters from the NXP i.MX8M Plus benchmarking report:

  cache_warmup_penalty_pct  <-- cold/warm cache miss ratio
  mem_contention_prob       <-- cache miss spike frequency
  cpu_scale_factor          <-- IPC ratio x86/ARM
  thermal_drift_pct         <-- cycle count drift over repeated runs

