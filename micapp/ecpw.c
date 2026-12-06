/* ecpw: minimal PipeWire filter node for the EchoCancel engine, loaded from Python via ctypes.
 *
 * One pw_filter "echocancel_engine" with 5 input ports (mic, ref_L, ref_R, share_L, share_R) and 1 output port
 * (out). All ports live in one node -> PipeWire delivers them in the same graph cycle (sample-aligned, one clock).
 * The RT process() callback only copies between the graph buffers and two lock-free ring buffers; the model runs
 * in Python (ec_read / ec_write release the GIL through ctypes), so a slow or stalled Python can only underrun
 * this node's own output, never the speaker driver.
 *
 * Build: see build.sh (headers from third_party/pw-include, links the system libpipewire-0.3.so.0).
 */
#include <errno.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <pipewire/filter.h>
#include <pipewire/pipewire.h>
#include <spa/pod/builder.h>
#include <spa/utils/ringbuffer.h>

#define NIN 5
#define IN_FRAMES (1u << 16)  /* power of two */
#define OUT_FRAMES (1u << 16)

static const char *in_names[NIN] = {"in_mic", "in_ref_L", "in_ref_R", "in_share_L", "in_share_R"};

struct port {
    int dummy;
};

static struct {
    struct pw_thread_loop *loop;
    struct pw_filter *filter;
    struct port *in[NIN];
    struct port *out;
    struct spa_ringbuffer in_rb, out_rb;
    float in_buf[IN_FRAMES * NIN];
    float out_buf[OUT_FRAMES];
    int efd;
    atomic_uint underruns, overruns, quantum, rate, cycles, state, drop_req;
    int inited;
} g;

static void on_process(void *data, struct spa_io_position *pos) {
    (void)data;
    uint32_t n = pos ? pos->clock.duration : 0;
    if (n == 0) return;
    atomic_store(&g.quantum, n);
    if (pos) atomic_store(&g.rate, pos->clock.rate.denom);
    atomic_fetch_add(&g.cycles, 1);

    /* ---- inputs -> interleaved in-ring */
    float *src[NIN];
    for (int c = 0; c < NIN; c++) src[c] = pw_filter_get_dsp_buffer(g.in[c], n);
    uint32_t idx;
    int32_t fill = spa_ringbuffer_get_write_index(&g.in_rb, &idx);
    if (fill < 0 || (uint32_t)fill + n > IN_FRAMES) {
        atomic_fetch_add(&g.overruns, 1);
    } else {
        for (uint32_t i = 0; i < n; i++) {
            float *d = &g.in_buf[((idx + i) & (IN_FRAMES - 1)) * NIN];
            for (int c = 0; c < NIN; c++) d[c] = src[c] ? src[c][i] : 0.0f;
        }
        spa_ringbuffer_write_update(&g.in_rb, idx + n);
        uint64_t one = 1;
        ssize_t r = write(g.efd, &one, sizeof one);
        (void)r;
    }

    /* ---- out-ring -> output (silence on underrun) */
    float *dst = pw_filter_get_dsp_buffer(g.out, n);
    if (!dst) return;
    uint32_t ridx;
    int32_t avail = spa_ringbuffer_get_read_index(&g.out_rb, &ridx);
    uint32_t drop = atomic_exchange(&g.drop_req, 0);  /* drops requested by Python, done on the reader side */
    if (drop > (uint32_t)SPA_MAX(avail, 0)) drop = SPA_MAX(avail, 0);
    if (drop) { ridx += drop; avail -= drop; spa_ringbuffer_read_update(&g.out_rb, ridx); }
    if (avail < (int32_t)n) {
        memset(dst, 0, n * sizeof(float));
        if (atomic_load(&g.state) == PW_FILTER_STATE_STREAMING) atomic_fetch_add(&g.underruns, 1);
        return;
    }
    spa_ringbuffer_read_data(&g.out_rb, g.out_buf, OUT_FRAMES * sizeof(float),
                             (ridx & (OUT_FRAMES - 1)) * sizeof(float), dst, n * sizeof(float));
    spa_ringbuffer_read_update(&g.out_rb, ridx + n);
}

static void on_state(void *data, enum pw_filter_state old, enum pw_filter_state state, const char *error) {
    (void)data; (void)old; (void)error;
    atomic_store(&g.state, (unsigned)state);
}

static const struct pw_filter_events filter_events = {
    PW_VERSION_FILTER_EVENTS,
    .process = on_process,
    .state_changed = on_state,
};

static struct port *add_port(enum spa_direction dir, const char *name) {
    return pw_filter_add_port(g.filter, dir, PW_FILTER_PORT_FLAG_MAP_BUFFERS, sizeof(struct port),
                              pw_properties_new(PW_KEY_FORMAT_DSP, "32 bit float mono audio", PW_KEY_PORT_NAME, name,
                                                NULL),
                              NULL, 0);
}

/* latency e.g. "1024/48000". Returns 0 on success. */
int ec_open(const char *node_name, const char *latency) {
    if (g.inited) return -EBUSY;
    pw_init(NULL, NULL);
    memset(&g, 0, sizeof g);
    spa_ringbuffer_init(&g.in_rb);
    spa_ringbuffer_init(&g.out_rb);
    g.efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    g.loop = pw_thread_loop_new("ecpw", NULL);
    if (!g.loop) return -1;
    g.filter = pw_filter_new_simple(
        pw_thread_loop_get_loop(g.loop), node_name,
        pw_properties_new(PW_KEY_MEDIA_TYPE, "Audio", PW_KEY_MEDIA_CATEGORY, "Filter", PW_KEY_MEDIA_ROLE, "DSP",
                          PW_KEY_NODE_NAME, node_name, PW_KEY_NODE_DESCRIPTION, "EchoCancel engine",
                          PW_KEY_NODE_LATENCY, latency, "node.autoconnect", "false", NULL),
        &filter_events, NULL);
    if (!g.filter) return -2;
    for (int c = 0; c < NIN; c++) g.in[c] = add_port(SPA_DIRECTION_INPUT, in_names[c]);
    g.out = add_port(SPA_DIRECTION_OUTPUT, "out");
    if (pw_filter_connect(g.filter, PW_FILTER_FLAG_RT_PROCESS, NULL, 0) < 0) return -3;
    if (pw_thread_loop_start(g.loop) < 0) return -4;
    g.inited = 1;
    return 0;
}

void ec_close(void) {
    if (!g.inited) return;
    pw_thread_loop_stop(g.loop);
    pw_filter_destroy(g.filter);
    pw_thread_loop_destroy(g.loop);
    close(g.efd);
    g.inited = 0;
    pw_deinit();
}

/* Frames waiting in the input ring. */
int ec_in_avail(void) {
    uint32_t idx;
    return spa_ringbuffer_get_read_index(&g.in_rb, &idx);
}

/* Read exactly `frames` interleaved NIN-channel frames; waits up to timeout_ms. Returns frames or 0 on timeout. */
int ec_read(float *buf, int frames, int timeout_ms) {
    uint32_t idx;
    for (;;) {
        int32_t avail = spa_ringbuffer_get_read_index(&g.in_rb, &idx);
        if (avail >= frames) break;
        struct pollfd p = {.fd = g.efd, .events = POLLIN};
        if (poll(&p, 1, timeout_ms) <= 0) return 0;
        uint64_t v;
        ssize_t r = read(g.efd, &v, sizeof v);
        (void)r;
    }
    spa_ringbuffer_read_data(&g.in_rb, g.in_buf, sizeof g.in_buf, (idx & (IN_FRAMES - 1)) * NIN * sizeof(float), buf,
                             (uint32_t)frames * NIN * sizeof(float));
    spa_ringbuffer_read_update(&g.in_rb, idx + frames);
    return frames;
}

/* Drop everything queued: input now, output at the next cycle (reader side). */
void ec_flush(void) {
    uint32_t idx;
    int32_t a = spa_ringbuffer_get_read_index(&g.in_rb, &idx);
    if (a > 0) spa_ringbuffer_read_update(&g.in_rb, idx + a);
    a = spa_ringbuffer_get_write_index(&g.out_rb, &idx);
    if (a > 0) atomic_store(&g.drop_req, (unsigned)a);
}

/* Queue mono output frames. Returns frames written (fewer if the ring is full). */
int ec_write(const float *buf, int frames) {
    uint32_t idx;
    int32_t fill = spa_ringbuffer_get_write_index(&g.out_rb, &idx);
    if (fill < 0) fill = 0;
    if ((uint32_t)fill + frames > OUT_FRAMES) frames = OUT_FRAMES - fill;
    spa_ringbuffer_write_data(&g.out_rb, g.out_buf, sizeof g.out_buf, (idx & (OUT_FRAMES - 1)) * sizeof(float), buf,
                              (uint32_t)frames * sizeof(float));
    spa_ringbuffer_write_update(&g.out_rb, idx + frames);
    return frames;
}

/* Frames queued for output. */
int ec_out_fill(void) {
    uint32_t idx;
    return spa_ringbuffer_get_write_index(&g.out_rb, &idx);
}

/* Drop up to `frames` queued output frames (latency trim). */
int ec_out_drop(int frames) {
    if (frames > 0) atomic_fetch_add(&g.drop_req, (unsigned)frames);
    return frames;
}

/* stats: [underruns, overruns, quantum, rate, cycles, state] */
void ec_stats(unsigned *s) {
    s[0] = atomic_load(&g.underruns);
    s[1] = atomic_load(&g.overruns);
    s[2] = atomic_load(&g.quantum);
    s[3] = atomic_load(&g.rate);
    s[4] = atomic_load(&g.cycles);
    s[5] = atomic_load(&g.state);
}
