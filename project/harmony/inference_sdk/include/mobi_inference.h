#ifndef MOBI_INFERENCE_H
#define MOBI_INFERENCE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define MOBI_API __attribute__((visibility("default")))
#define MOBI_ABI_VERSION 1u

/* ABI v1 uses the application's single, process-wide loaded model. All callbacks
 * run synchronously on the calling thread. Copy their bytes before returning. */
typedef void (*MobiWrite)(void *context, const char *bytes, size_t length);
typedef struct { const char *bytes; size_t length; } MobiString;
enum MobiOperation {
    MOBI_LOAD = 1, MOBI_GENERATE, MOBI_CHAT, MOBI_COMPLETE_TEXT, MOBI_PROFILE,
    MOBI_AGENT_PREFILL, MOBI_AGENT_STEP, MOBI_AGENT_RESET,
    MOBI_OP_TEST, MOBI_OMC_TEST, MOBI_CPU_BENCH
};
typedef struct {
    int32_t available;
    int32_t prompt_tokens, generated_tokens;
    int64_t vision_us, audio_us, prefill_us, decode_us;
    float image_megapixels;
} MobiPerfV1;
typedef struct {
    uint32_t operation;
    MobiString input;
    const char *backend; /* load only: cpu, online, offline, full_npu, offline_npu2 */
    int32_t max_new_tokens;
    uint64_t request_id;
    void *context;
    MobiWrite token;
    MobiWrite result;
    MobiPerfV1 *perf; /* optional per-call output; available=0 when not measured */
} MobiRequestV1;
MOBI_API uint32_t mobi_abi_version(void);
/* Reserve a chat or isolated-text ID before scheduling. Release it if scheduling
 * fails. Execution releases its own reservation. Other operations use ID zero. */
MOBI_API uint64_t mobi_reserve_v1(uint32_t operation);
MOBI_API void mobi_abandon_v1(uint32_t operation, uint64_t id);
MOBI_API int mobi_execute_v1(const MobiRequestV1 *request);
MOBI_API int mobi_cancel_v1(uint32_t operation);
MOBI_API int mobi_busy_v1(void);
MOBI_API uint32_t mobi_online_compiles_v1(void);
MOBI_API void mobi_reset_v1(void);
MOBI_API void mobi_unload_v1(void);
/* Returns a static status string. Input alternates user and assistant turns. */
MOBI_API const char *mobi_restore_v1(const MobiString *messages, uint32_t count);
MOBI_API void mobi_init_log_v1(const char *path);
MOBI_API int mobi_debug_v1(int enabled);
MOBI_API void mobi_logs_v1(void *context, MobiWrite write);
MOBI_API void mobi_clear_logs_v1(void);
MOBI_API void mobi_set_cpu_precision_v1(const char *mode);
MOBI_API void mobi_set_cpu_memory_v1(const char *mode);
/* Raw resources are extracted by the application before configuring the runtime. */
MOBI_API int mobi_configure_opp_v1(const char *path, void *context, MobiWrite error);
#ifdef __cplusplus
}
#endif
#endif
