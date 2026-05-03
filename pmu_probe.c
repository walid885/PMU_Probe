/*
 * pmu_probe.c
 *
 * Systematically probes PMU counter accessibility and measures
 * inference-relevant hardware events. Outputs structured JSON.
 *
 * Build:  gcc -O2 -std=gnu99 -o pmu_probe pmu_probe.c -lm
 * Run:    ./pmu_probe
 *
 * Author: [your name]
 * Date:   [date]
 * 
 * Context: Preparatory tool for PMU visibility investigation
 *          under seL4 hypervisor on NXP i.MX8M Plus.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <linux/perf_event.h>
#include <stdint.h>

/* ── Helpers ─────────────────────────────────────────────────── */

static long perf_event_open(struct perf_event_attr *hw_event,
                             pid_t pid, int cpu,
                             int group_fd, unsigned long flags)
{
    return syscall(__NR_perf_event_open, hw_event,
                   pid, cpu, group_fd, flags);
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ── Counter descriptor ──────────────────────────────────────── */

typedef struct {
    const char *name;           /* human name                  */
    const char *m2_param;       /* Methodology 2 parameter it calibrates */
    uint32_t    type;           /* PERF_TYPE_*                 */
    uint64_t    config;         /* PERF_COUNT_HW_* or PERF_COUNT_SW_* */
    int         fd;             /* file descriptor, -1 = blocked */
    uint64_t    cold_val;       /* value during cold-cache run  */
    uint64_t    warm_val;       /* value during warm-cache run  */
    int         accessible;     /* 1 = open succeeded           */
    int         error;          /* errno when open failed       */
} Counter;

/* The counters we probe -- chosen for direct relevance to
   Methodology 2 simulation parameters                          */
static Counter counters[] = {
    {
        "cpu_cycles",
        "cpu_scale_factor / thermal_drift_pct",
        PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES,
        -1, 0, 0, 0, 0
    },
    {
        "instructions",
        "cpu_scale_factor (IPC component)",
        PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS,
        -1, 0, 0, 0, 0
    },
    {
        "cache_references",
        "mem_contention_prob (denominator)",
        PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_REFERENCES,
        -1, 0, 0, 0, 0
    },
    {
        "cache_misses",
        "cache_warmup_penalty_pct / mem_contention_prob",
        PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES,
        -1, 0, 0, 0, 0
    },
    {
        "branch_misses",
        "jitter_cv (branch misprediction component)",
        PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES,
        -1, 0, 0, 0, 0
    },
    {
        "bus_cycles",
        "mem_contention_factor",
        PERF_TYPE_HARDWARE, PERF_COUNT_HW_BUS_CYCLES,
        -1, 0, 0, 0, 0
    },
    {
        "stalled_cycles_frontend",
        "cold_cache_penalty (instruction fetch stalls)",
        PERF_TYPE_HARDWARE, PERF_COUNT_HW_STALLED_CYCLES_FRONTEND,
        -1, 0, 0, 0, 0
    },
    {
        "stalled_cycles_backend",
        "mem_contention_factor (data stalls)",
        PERF_TYPE_HARDWARE, PERF_COUNT_HW_STALLED_CYCLES_BACKEND,
        -1, 0, 0, 0, 0
    },
    {
        "sw_page_faults",
        "OS scheduling jitter",
        PERF_TYPE_SOFTWARE, PERF_COUNT_SW_PAGE_FAULTS,
        -1, 0, 0, 0, 0
    },
    {
        "sw_context_switches",
        "jitter_cv (OS preemption component)",
        PERF_TYPE_SOFTWARE, PERF_COUNT_SW_CONTEXT_SWITCHES,
        -1, 0, 0, 0, 0
    },
};

#define N_COUNTERS (sizeof(counters) / sizeof(counters[0]))

/* ── Workload ────────────────────────────────────────────────── */

/*
 * Simulates one neural network inference forward pass:
 * a 512x512 matrix multiply mimicking a large linear layer,
 * followed by a ReLU-like activation pass.
 * Memory footprint: ~3 x 512 x 512 x 4 bytes = ~3 MB
 * This exceeds typical L2 cache, producing measurable cache pressure.
 */
static void inference_workload(void)
{
    static float *A = NULL, *B = NULL, *C = NULL;
    const int N = 512;

    if (!A) {
        A = malloc(N * N * sizeof(float));
        B = malloc(N * N * sizeof(float));
        C = malloc(N * N * sizeof(float));
        for (int i = 0; i < N * N; i++) {
            A[i] = (float)i       * 0.0001f;
            B[i] = (float)(N*N-i) * 0.0001f;
        }
    }

    memset(C, 0, N * N * sizeof(float));

    /* Matrix multiply -- compute-bound, mimics conv/linear layer */
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++) {
            float aik = A[i*N+k];
            for (int j = 0; j < N; j++)
                C[i*N+j] += aik * B[k*N+j];
        }

    /* ReLU pass -- memory-bound, mimics activation layer */
    for (int i = 0; i < N * N; i++)
        C[i] = C[i] > 0.0f ? C[i] : 0.0f;

    /* Prevent dead code elimination */
    volatile float sink = C[N/2 * N + N/2];
    (void)sink;
}

/* ── Counter management ──────────────────────────────────────── */

static void open_all_counters(void)
{
    for (size_t i = 0; i < N_COUNTERS; i++) {
        struct perf_event_attr pe;
        memset(&pe, 0, sizeof(pe));
        pe.type           = counters[i].type;
        pe.size           = sizeof(pe);
        pe.config         = counters[i].config;
        pe.disabled       = 1;
        pe.exclude_kernel = 1;
        pe.exclude_hv     = 1;

        long fd = perf_event_open(&pe, 0, -1, -1, 0);
        if (fd < 0) {
            counters[i].fd         = -1;
            counters[i].accessible = 0;
            counters[i].error      = errno;
        } else {
            counters[i].fd         = (int)fd;
            counters[i].accessible = 1;
            counters[i].error      = 0;
        }
    }
}

static void reset_and_enable(void)
{
    for (size_t i = 0; i < N_COUNTERS; i++) {
        if (counters[i].fd >= 0) {
            ioctl(counters[i].fd, PERF_EVENT_IOC_RESET,  0);
            ioctl(counters[i].fd, PERF_EVENT_IOC_ENABLE, 0);
        }
    }
}

static void disable_and_read(int warm)
{
    for (size_t i = 0; i < N_COUNTERS; i++) {
        if (counters[i].fd >= 0) {
            ioctl(counters[i].fd, PERF_EVENT_IOC_DISABLE, 0);
            uint64_t val = 0;
            read(counters[i].fd, &val, sizeof(val));
            if (warm)
                counters[i].warm_val = val;
            else
                counters[i].cold_val = val;
        }
    }
}

static void close_all_counters(void)
{
    for (size_t i = 0; i < N_COUNTERS; i++)
        if (counters[i].fd >= 0) {
            close(counters[i].fd);
            counters[i].fd = -1;
        }
}

/* ── Thermal drift measurement ───────────────────────────────── */

/*
 * Run the workload N_THERMAL times and record cycle counts.
 * A rising trend = thermal throttling.
 * Directly measures Methodology 2's thermal_drift_pct parameter.
 */
#define N_THERMAL 8

static double thermal_cycles[N_THERMAL];

static void measure_thermal_drift(void)
{
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type           = PERF_TYPE_HARDWARE;
    pe.size           = sizeof(pe);
    pe.config         = PERF_COUNT_HW_CPU_CYCLES;
    pe.disabled       = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv     = 1;

    int fd = (int)perf_event_open(&pe, 0, -1, -1, 0);

    for (int r = 0; r < N_THERMAL; r++) {
        if (fd >= 0) {
            ioctl(fd, PERF_EVENT_IOC_RESET,  0);
            ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
        }

        inference_workload();

        if (fd >= 0) {
            ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
            uint64_t val = 0;
            read(fd, &val, sizeof(val));
            thermal_cycles[r] = (double)val;
        } else {
            /* Fallback: use wall time */
            double t0 = now_ms();
            inference_workload();
            thermal_cycles[r] = (now_ms() - t0) * 1e6;
        }
    }

    if (fd >= 0) close(fd);
}

/* ── JSON output ─────────────────────────────────────────────── */

static void print_json(void)
{
    /* System info */
    FILE *cpuinfo = fopen("/proc/cpuinfo", "r");
    char cpu_model[256] = "unknown";
    if (cpuinfo) {
        char line[512];
        while (fgets(line, sizeof(line), cpuinfo)) {
            if (strncmp(line, "model name", 10) == 0) {
                char *colon = strchr(line, ':');
                if (colon) {
                    char *name = colon + 2;
                    name[strcspn(name, "\n")] = 0;
                    strncpy(cpu_model, name, sizeof(cpu_model)-1);
                    break;
                }
            }
        }
        fclose(cpuinfo);
    }

    /* Architecture */
    FILE *arch_pipe = popen("uname -m", "r");
    char arch[64] = "unknown";
    if (arch_pipe) {
        fgets(arch, sizeof(arch), arch_pipe);
        arch[strcspn(arch, "\n")] = 0;
        pclose(arch_pipe);
    }

    /* Kernel version */
    FILE *kern_pipe = popen("uname -r", "r");
    char kernel[128] = "unknown";
    if (kern_pipe) {
        fgets(kernel, sizeof(kernel), kern_pipe);
        kernel[strcspn(kernel, "\n")] = 0;
        pclose(kern_pipe);
    }

    printf("{\n");
    printf("  \"tool\": \"pmu_probe\",\n");
    printf("  \"purpose\": \"PMU visibility characterization for seL4 VM investigation\",\n");
    printf("  \"system\": {\n");
    printf("    \"cpu_model\": \"%s\",\n", cpu_model);
    printf("    \"architecture\": \"%s\",\n", arch);
    printf("    \"kernel\": \"%s\",\n", kernel);
    printf("    \"execution_environment\": \"bare_linux\"\n");
    printf("  },\n");

    /* Counter accessibility summary */
    int n_accessible = 0;
    for (size_t i = 0; i < N_COUNTERS; i++)
        if (counters[i].accessible) n_accessible++;

    printf("  \"pmu_accessibility\": {\n");
    printf("    \"total_probed\": %zu,\n", N_COUNTERS);
    printf("    \"accessible\": %d,\n", n_accessible);
    printf("    \"blocked\": %zu,\n", N_COUNTERS - n_accessible);
    printf("    \"note\": \"Under seL4 VM without passthrough, "
           "accessible is expected to be 0\",\n");
    printf("    \"counters\": [\n");

    for (size_t i = 0; i < N_COUNTERS; i++) {
        Counter *c = &counters[i];
        printf("      {\n");
        printf("        \"name\": \"%s\",\n", c->name);
        printf("        \"m2_simulation_parameter\": \"%s\",\n", c->m2_param);
        printf("        \"accessible\": %s,\n",
               c->accessible ? "true" : "false");
        if (!c->accessible)
            printf("        \"block_reason\": \"%s\",\n",
                   strerror(c->error));
        if (c->accessible) {
            printf("        \"cold_cache_value\": %llu,\n",
                   (unsigned long long)c->cold_val);
            printf("        \"warm_cache_value\": %llu,\n",
                   (unsigned long long)c->warm_val);
            if (c->warm_val > 0)
                printf("        \"cold_warm_ratio\": %.4f,\n",
                       (double)c->cold_val / c->warm_val);
        }
        printf("        \"sel4_vm_expected\": \"blocked\"\n");
        printf("      }%s\n", i < N_COUNTERS-1 ? "," : "");
    }
    printf("    ]\n");
    printf("  },\n");

    /* Methodology 2 calibration */
    uint64_t cold_cycles = 0, warm_cycles = 0;
    uint64_t cold_miss   = 0, warm_miss   = 0;
    uint64_t cold_ref    = 0, warm_ref    = 0;
    uint64_t cold_instr  = 0;

    for (size_t i = 0; i < N_COUNTERS; i++) {
        if (!counters[i].accessible) continue;
        if (strcmp(counters[i].name, "cpu_cycles")      == 0) {
            cold_cycles = counters[i].cold_val;
            warm_cycles = counters[i].warm_val;
        }
        if (strcmp(counters[i].name, "cache_misses")    == 0) {
            cold_miss = counters[i].cold_val;
            warm_miss = counters[i].warm_val;
        }
        if (strcmp(counters[i].name, "cache_references")== 0) {
            cold_ref = counters[i].cold_val;
            warm_ref = counters[i].warm_val;
        }
        if (strcmp(counters[i].name, "instructions")    == 0)
            cold_instr = counters[i].cold_val;
    }

    printf("  \"methodology2_calibration\": {\n");
    printf("    \"note\": \"Measured values vs Methodology 2 estimates\",\n");

    /* Cache warmup penalty */
    if (cold_cycles > 0 && warm_cycles > 0) {
        double measured = (double)cold_cycles / warm_cycles;
        printf("    \"cache_warmup_penalty\": {\n");
        printf("      \"parameter\": \"cache_warmup_penalty_pct\",\n");
        printf("      \"m2_estimate_pct\": 15.0,\n");
        printf("      \"measured_ratio\": %.4f,\n", measured);
        printf("      \"measured_pct\": %.2f,\n", (measured-1.0)*100.0);
        printf("      \"error_pct\": %.2f\n",
               fabs((measured-1.0)*100.0 - 15.0));
        printf("    },\n");
    }

    /* Cache miss rate (mem contention proxy) */
    if (cold_ref > 0) {
        double cold_miss_rate = 100.0 * cold_miss / cold_ref;
        double warm_miss_rate = warm_ref > 0 ?
                                100.0 * warm_miss / warm_ref : 0.0;
        printf("    \"cache_miss_rate\": {\n");
        printf("      \"parameter\": \"mem_contention_prob\",\n");
        printf("      \"m2_estimate_pct\": 4.0,\n");
        printf("      \"cold_miss_rate_pct\": %.2f,\n", cold_miss_rate);
        printf("      \"warm_miss_rate_pct\": %.2f,\n", warm_miss_rate);
        printf("      \"note\": \"High cold miss rate = "
               "cache_warmup_penalty is dominant\"\n");
        printf("    },\n");
    }

    /* IPC -- proxy for cpu_scale_factor */
    if (cold_cycles > 0 && cold_instr > 0) {
        double ipc = (double)cold_instr / cold_cycles;
        /* ARM Cortex-A53 IPC ~1.0-1.5, x86 Ryzen ~3.0-4.5 */
        double arm_ipc_estimate = 1.2;
        double ipc_ratio = ipc / arm_ipc_estimate;
        printf("    \"ipc_analysis\": {\n");
        printf("      \"parameter\": \"cpu_scale_factor\",\n");
        printf("      \"m2_range\": \"3.4 - 4.5\",\n");
        printf("      \"measured_x86_ipc\": %.3f,\n", ipc);
        printf("      \"arm_a53_ipc_estimate\": %.1f,\n", arm_ipc_estimate);
        printf("      \"ipc_component_of_scale\": %.2f,\n", ipc_ratio);
        printf("      \"note\": \"Full scale also includes SIMD width "
               "difference: x86 AVX2 256bit vs ARM NEON 128bit = 2x\"\n");
        printf("    },\n");
    }

    /* Thermal drift */
    printf("    \"thermal_drift\": {\n");
    printf("      \"parameter\": \"thermal_drift_pct\",\n");
    printf("      \"m2_estimate_pct\": \"2.0 - 3.0\",\n");
    printf("      \"samples\": [");
    double first = thermal_cycles[0];
    for (int r = 0; r < N_THERMAL; r++) {
        printf("%.0f%s", thermal_cycles[r],
               r < N_THERMAL-1 ? ", " : "");
    }
    printf("],\n");
    if (first > 0) {
        double last  = thermal_cycles[N_THERMAL-1];
        double drift = (last - first) / first * 100.0;
        printf("      \"first_to_last_drift_pct\": %.2f,\n", drift);
        printf("      \"note\": \"%s\"\n",
               drift > 2.0 ? "Thermal throttling visible" :
               drift < 0.0 ? "Frequency boost decaying (turbo)" :
               "Stable - no significant thermal effect at this scale");
    }
    printf("    }\n");

    printf("  },\n");

    /* seL4 impact prediction */
    printf("  \"sel4_impact_prediction\": {\n");
    printf("    \"counters_that_will_be_blocked\": %zu,\n", N_COUNTERS);
    printf("    \"visibility_after_passthrough_patch\": \"all %zu\",\n",
           N_COUNTERS);
    printf("    \"inference_benchmarking_impact\": {\n");
    printf("      \"without_passthrough\": "
           "\"latency measured by wall clock only, "
           "no hardware event attribution possible\",\n");
    printf("      \"with_passthrough\": "
           "\"full hardware event attribution, "
           "cache miss rates, IPC, thermal drift all measurable\"\n");
    printf("    }\n");
    printf("  }\n");
    printf("}\n");
}

/* ── Main ────────────────────────────────────────────────────── */

int main(void)
{
    fprintf(stderr, "pmu_probe: probing hardware counter accessibility\n");
    fprintf(stderr, "  If counters are blocked, try:\n");
    fprintf(stderr, "  sudo sysctl -w kernel.perf_event_paranoid=1\n\n");

    /* Phase 1: open all counters */
    fprintf(stderr, "Phase 1: opening counters...\n");
    open_all_counters();

    /* Phase 2: cold cache run */
    fprintf(stderr, "Phase 2: cold cache workload...\n");
    reset_and_enable();
    inference_workload();
    disable_and_read(0);

    /* Phase 3: warm cache run */
    fprintf(stderr, "Phase 3: warm cache workload...\n");
    reset_and_enable();
    inference_workload();
    disable_and_read(1);

    /* Phase 4: thermal drift */
    fprintf(stderr, "Phase 4: thermal drift measurement (%d runs)...\n",
            N_THERMAL);
    measure_thermal_drift();

    /* Phase 5: close */
    close_all_counters();

    /* Output JSON to stdout */
    fprintf(stderr, "Phase 5: generating report...\n\n");
    print_json();

    return 0;
}
