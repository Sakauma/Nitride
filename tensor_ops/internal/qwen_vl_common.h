#ifndef ONNX_TRANSLATOR_INTERNAL_QWEN_VL_COMMON_H
#define ONNX_TRANSLATOR_INTERNAL_QWEN_VL_COMMON_H

static inline int qwen_mrope_axis_for_band(int i, int sec_t, int sec_h, int sec_w, int freq_interleaved) {
    if (!freq_interleaved) {
        return (i < sec_t) ? 0 : ((i < sec_t + sec_h) ? 1 : 2);
    }
    int rem[3] = {sec_t, sec_h, sec_w};
    int cur = 0;
    for (int step = 0; step <= i; ++step) {
        int picked = -1;
        for (int tries = 0; tries < 3; ++tries) {
            int cand = (cur + tries) % 3;
            if (rem[cand] > 0) {
                picked = cand;
                break;
            }
        }
        if (picked < 0) return 2;
        if (step == i) return picked;
        rem[picked]--;
        cur = (picked + 1) % 3;
    }
    return 2;
}

#endif
