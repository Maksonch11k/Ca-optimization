#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdint>
#include <cstdio>
#include <omp.h>
#include "hit.h"

struct alignas(64) ThreadCounter {
    long long value = 0;
};

struct Config {
    std::string input, output, kind = "static";
    int realization = 1, threads = -1, chunk_size = 1000;
};

void parse_args(int argc, char* argv[], Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) cfg.input = argv[++i];
        else if (arg == "--output" && i + 1 < argc) cfg.output = argv[++i];
        else if (arg == "--realization" && i + 1 < argc) cfg.realization = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) cfg.threads = std::stoi(argv[++i]);
        else if (arg == "--kind" && i + 1 < argc) cfg.kind = argv[++i];
        else if (arg == "--chunk_size" && i + 1 < argc) cfg.chunk_size = std::stoi(argv[++i]);
    }
}

int main(int argc, char* argv[]) {
    Config cfg;
    parse_args(argc, argv, cfg);

    std::ifstream in(cfg.input);
    long long N = 0;
    if (!(in >> N)) return 1;
    in.close();

    const float* r = get_axis_range();
    const float box_volume = (r[1] - r[0]) * (r[3] - r[2]) * (r[5] - r[4]);

    long long total_hits = 0;
    int n_threads = (cfg.realization == 1) ? 0 : (cfg.threads > 0 ? cfg.threads : omp_get_max_threads());
    if (cfg.realization != 1) omp_set_num_threads(n_threads);

    const float norm = 1.0f / 16777216.0f;
    const float scale = 2.0f * norm;

    double start_time = omp_get_wtime();

    auto run_sim = [&](long long start, long long end) -> long long {
        uint64_t s1 = 0x1234567890ABCDEFULL + start;
        uint64_t s2 = 0xABCDEF1234567890ULL + start;
        long long count = 0;

        for (long long i = start; i < end - 1; i += 2) {
            s1 = s1 * 6364136223846793005ULL + 1;
            s2 = s2 * 6364136223846793005ULL + 1;

            float x1 = (s1 & 0xFFFFFF) * scale;
            float y1 = ((s1 >> 24) & 0xFFFFFF) * scale - 1.0f;
            float z1 = ((s1 >> 40) & 0xFFFFFF) * (norm * 2.0f) - 1.0f; 

            float x2 = (s2 & 0xFFFFFF) * scale;
            float y2 = ((s2 >> 24) & 0xFFFFFF) * scale - 1.0f;
            float z2 = ((s2 >> 40) & 0xFFFFFF) * (norm * 2.0f) - 1.0f;

            if ((4.0f * (y1 * y1 + z1 * z1)) <= (x1 * x1 * x1 * (2.0f - x1))) count++;
            if ((4.0f * (y2 * y2 + z2 * z2)) <= (x2 * x2 * x2 * (2.0f - x2))) count++;
        }
        if ((end - start) % 2 != 0) {
            s1 = s1 * 6364136223846793005ULL + 1;
            float x = (s1 & 0xFFFFFF) * scale;
            float y = ((s1 >> 24) & 0xFFFFFF) * scale - 1.0f;
            float z = ((s1 >> 40) & 0xFFFFFF) * scale - 1.0f;
            if ((4.0f * (y * y + z * z)) <= (x * x * x * (2.0f - x))) count++;
        }
        return count;
    };

    if (cfg.realization == 1) {
        total_hits = run_sim(0, N);
    } 
    else if (cfg.realization == 2) {
        std::vector<ThreadCounter> thread_hits(n_threads);
        if (cfg.kind == "dynamic") {
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                long long local_cnt = 0;
                #pragma omp for schedule(dynamic, cfg.chunk_size)
                for (long long i = 0; i < N; i += 10000) {
                    long long end = (i + 10000 > N) ? N : i + 10000;
                    local_cnt += run_sim(i, end);
                }
                thread_hits[tid].value = local_cnt;
            }
        } else {
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                long long local_cnt = 0;
                #pragma omp for schedule(static, cfg.chunk_size)
                for (long long i = 0; i < N; i += 10000) {
                    long long end = (i + 10000 > N) ? N : i + 10000;
                    local_cnt += run_sim(i, end);
                }
                thread_hits[tid].value = local_cnt;
            }
        }
        for (int i = 0; i < n_threads; ++i) total_hits += thread_hits[i].value;
    } 
    else if (cfg.realization == 3) {
        std::vector<ThreadCounter> thread_hits(n_threads);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            int nt = omp_get_num_threads();
            long long chunk = N / nt;
            long long start = tid * chunk;
            long long end = (tid == nt - 1) ? N : start + chunk;
            thread_hits[tid].value = run_sim(start, end);
        }
        for (int i = 0; i < n_threads; ++i) total_hits += thread_hits[i].value;
    }

    double end_time = omp_get_wtime();
    double res_volume = (double)box_volume * ((double)total_hits / N);

    FILE* out_f = fopen(cfg.output.c_str(), "w");
    if (out_f) {
        fprintf(out_f, "%g\n", res_volume);
        fclose(out_f);
    }

    printf("Time (%i thread(s)): %g ms\n", n_threads, (end_time - start_time) * 1000.0);
    fflush(stdout);

    return 0;
}