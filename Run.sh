gcc -O2 -std=gnu99 -o pmu_probe pmu_probe.c -lm
sudo sysctl -w kernel.perf_event_paranoid=1
./pmu_probe > pmu_report.json
cat pmu_report.json
python3 report.py