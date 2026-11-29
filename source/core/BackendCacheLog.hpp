// Backend cache diagnostics must also reach Harmony App stdout capture.
#ifndef MNN_BACKEND_CACHE_LOG_HPP
#define MNN_BACKEND_CACHE_LOG_HPP

#include <MNN/MNNDefine.h>
#include <cstdarg>
#include <cstdio>

namespace MNN {
void notifyOnlineNpuCompileBegin();

inline void logBackendCache(const char* format, ...) {
    if (!MNNInferenceDebugLoggingEnabled()) return;
    char message[4096];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
#if defined(__OHOS__) && defined(MNN_USE_LOGCAT)
    // The Harmony App forwards its captured stdout to HiLog.
    std::fputs(message, stdout);
#else
    MNN_PRINT("%s", message);
#endif
}

class OnlineNpuCompileNotice {
public:
    OnlineNpuCompileNotice() {
        notifyOnlineNpuCompileBegin();
        logBackendCache("[NPU_CACHE] compile_begin: 首次加载，在线编译中，请等待\n");
    }
    ~OnlineNpuCompileNotice() { logBackendCache("[NPU_CACHE] compile_end\n"); }
};
} // namespace MNN

#endif
