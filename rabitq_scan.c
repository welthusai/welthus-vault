#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <pthread.h>

typedef struct {
    const uint64_t* db;
    size_t start;
    size_t end;
    uint64_t q[4];
    size_t best_idx;
    uint32_t min_dist;
} WorkerArg;

// Ultra-fast 256-bit (4x uint64_t) Hamming similarity scan using hardware POPCNT
void rabitq_top1_scan(const uint64_t* db, size_t n_docs, const uint64_t q[4], size_t* best_idx, uint32_t* min_dist) {
    uint32_t best_d = 9999;
    size_t best_i = 0;
    const uint64_t q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
    for (size_t i = 0; i < n_docs; ++i) {
        const uint64_t* row = db + (i * 4);
        uint32_t d = (uint32_t)(
            __builtin_popcountll(row[0] ^ q0) +
            __builtin_popcountll(row[1] ^ q1) +
            __builtin_popcountll(row[2] ^ q2) +
            __builtin_popcountll(row[3] ^ q3)
        );
        if (d < best_d) { best_d = d; best_i = i; }
    }
    *best_idx = best_i;
    *min_dist = best_d;
}

static void* _scan_worker(void* argp) {
    WorkerArg* a = (WorkerArg*)argp;
    size_t bi = a->start;
    uint32_t bd = 9999;
    const uint64_t q0 = a->q[0], q1 = a->q[1], q2 = a->q[2], q3 = a->q[3];
    for (size_t i = a->start; i < a->end; ++i) {
        const uint64_t* row = a->db + (i * 4);
        uint32_t d = (uint32_t)(
            __builtin_popcountll(row[0] ^ q0) +
            __builtin_popcountll(row[1] ^ q1) +
            __builtin_popcountll(row[2] ^ q2) +
            __builtin_popcountll(row[3] ^ q3)
        );
        if (d < bd) { bd = d; bi = i; }
    }
    a->best_idx = bi;
    a->min_dist = bd;
    return NULL;
}

// Parallel multi-threaded scan for 100M+ vector arenas (32 B/vec, 32x RAM compression vs FP32)
void rabitq_top1_scan_mt(const uint64_t* db, size_t n_docs, const uint64_t q[4], int n_threads, size_t* best_idx, uint32_t* min_dist) {
    if (n_threads <= 1 || n_docs < 4096) {
        rabitq_top1_scan(db, n_docs, q, best_idx, min_dist);
        return;
    }
    if (n_threads > 64) n_threads = 64;
    pthread_t threads[64];
    WorkerArg args[64];
    size_t chunk = (n_docs + (size_t)n_threads - 1) / (size_t)n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        size_t s = (size_t)t * chunk;
        if (s >= n_docs) break;
        size_t e = s + chunk;
        if (e > n_docs) e = n_docs;
        args[t].db = db;
        args[t].start = s;
        args[t].end = e;
        args[t].q[0] = q[0]; args[t].q[1] = q[1]; args[t].q[2] = q[2]; args[t].q[3] = q[3];
        args[t].best_idx = s;
        args[t].min_dist = 9999;
        pthread_create(&threads[t], NULL, _scan_worker, &args[t]);
        launched++;
    }
    uint32_t bd = 9999;
    size_t bi = 0;
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
        if (args[t].min_dist < bd) {
            bd = args[t].min_dist;
            bi = args[t].best_idx;
        }
    }
    *best_idx = bi;
    *min_dist = bd;
}
