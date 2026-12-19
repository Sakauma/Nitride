#ifndef TENSOR_OPS_INTERNAL_OTBPE_PRETOK_H
#define TENSOR_OPS_INTERNAL_OTBPE_PRETOK_H

#include <stddef.h>
#include <stdint.h>
#include "otbpe_format.h"

enum {
    OT_CP_OTHER = 0,
    OT_CP_CRLF = 1,
    OT_CP_WS = 2,
    OT_CP_LETTER = 3,
    OT_CP_DIGIT = 4
};

static inline size_t otbpe_next_utf8(const uint8_t* p, size_t len, uint32_t* out_cp) {
    if (len == 0) { *out_cp = 0; return 0; }
    uint8_t b0 = p[0];
    if (b0 < 0x80U) { *out_cp = b0; return 1; }
    if ((b0 & 0xE0U) == 0xC0U && len >= 2 && (p[1] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x1FU) << 6) | (uint32_t)(p[1] & 0x3FU);
        if (cp >= 0x80U) { *out_cp = cp; return 2; }
    } else if ((b0 & 0xF0U) == 0xE0U && len >= 3 && (p[1] & 0xC0U) == 0x80U && (p[2] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x0FU) << 12) | ((uint32_t)(p[1] & 0x3FU) << 6) | (uint32_t)(p[2] & 0x3FU);
        if (cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU)) { *out_cp = cp; return 3; }
    } else if ((b0 & 0xF8U) == 0xF0U && len >= 4 && (p[1] & 0xC0U) == 0x80U && (p[2] & 0xC0U) == 0x80U && (p[3] & 0xC0U) == 0x80U) {
        uint32_t cp = ((uint32_t)(b0 & 0x07U) << 18) | ((uint32_t)(p[1] & 0x3FU) << 12) | ((uint32_t)(p[2] & 0x3FU) << 6) | (uint32_t)(p[3] & 0x3FU);
        if (cp >= 0x10000U && cp <= 0x10FFFFU) { *out_cp = cp; return 4; }
    }
    *out_cp = 0xFFFD;
    return 1;
}

static inline int otbpe_cp_kind(uint32_t cp) {
    if (cp == 0x0DU || cp == 0x0AU) return OT_CP_CRLF;
    if (cp == 0x20U || cp == 0x09U || cp == 0x0BU || cp == 0x0CU || cp == 0x00A0U ||
        cp == 0x1680U || (cp >= 0x2000U && cp <= 0x200AU) || cp == 0x202FU || cp == 0x205FU || cp == 0x3000U) {
        return OT_CP_WS;
    }
    if ((cp >= '0' && cp <= '9') || cp == 0x00B2U || cp == 0x00B3U || cp == 0x00B9U ||
        (cp >= 0x0660U && cp <= 0x0669U) || (cp >= 0x06F0U && cp <= 0x06F9U) ||
        (cp >= 0x0966U && cp <= 0x096FU) || (cp >= 0x2070U && cp <= 0x2079U) ||
        (cp >= 0x2080U && cp <= 0x2089U) || (cp >= 0xFF10U && cp <= 0xFF19U)) {
        return OT_CP_DIGIT;
    }
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || cp == 0x00AAU || cp == 0x00B5U || cp == 0x00BAU ||
        (cp >= 0x00C0U && cp <= 0x02AFU && cp != 0x00D7U && cp != 0x00F7U) ||
        (cp >= 0x0370U && cp <= 0x052FU) || (cp >= 0x0531U && cp <= 0x0587U) ||
        (cp >= 0x05D0U && cp <= 0x05EAU) || (cp >= 0x0620U && cp <= 0x064AU) ||
        (cp >= 0x066EU && cp <= 0x06D3U) || (cp >= 0x0904U && cp <= 0x0939U) ||
        (cp >= 0x0E01U && cp <= 0x0E3AU) || (cp >= 0x0E40U && cp <= 0x0E4EU) ||
        (cp >= 0x1E00U && cp <= 0x1FFFU) || (cp >= 0x3041U && cp <= 0x3096U) ||
        (cp >= 0x30A1U && cp <= 0x30FAU) || (cp >= 0x3105U && cp <= 0x312FU) ||
        (cp >= 0x3400U && cp <= 0x4DBFU) || (cp >= 0x4E00U && cp <= 0x9FFFU) ||
        (cp >= 0xAC00U && cp <= 0xD7AFU) || (cp >= 0xF900U && cp <= 0xFAFFU) ||
        (cp >= 0xFF21U && cp <= 0xFF3AU) || (cp >= 0xFF41U && cp <= 0xFF5AU) ||
        (cp >= 0x20000U && cp <= 0x2FA1FU)) {
        return OT_CP_LETTER;
    }
    return OT_CP_OTHER;
}

static inline uint8_t otbpe_ascii_lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

static inline size_t otbpe_match_contraction(const uint8_t* buf, size_t pos, size_t len, int ci) {
    if (pos + 2 > len || buf[pos] != 0x27U) return 0;
    uint8_t c1 = ci ? otbpe_ascii_lower(buf[pos + 1]) : buf[pos + 1];
    if (pos + 3 <= len) {
        uint8_t c2 = ci ? otbpe_ascii_lower(buf[pos + 2]) : buf[pos + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    return 0;
}

static inline size_t otbpe_next_pretok_piece(const uint8_t* buf, size_t pos, size_t len, uint32_t mode) {
    if (pos >= len) return len;
    if (mode == OTBPE_PRETOK_WHITESPACE) {
        size_t i = pos;
        if (buf[i] == 0x0DU || buf[i] == 0x0AU) {
            while (i < len && (buf[i] == 0x0DU || buf[i] == 0x0AU)) i++;
        } else {
            if (buf[i] == 0x20U || buf[i] == 0x09U) i++;
            if (i < len && buf[i] != 0x20U && buf[i] != 0x09U && buf[i] != 0x0DU && buf[i] != 0x0AU) {
                while (i < len && buf[i] != 0x20U && buf[i] != 0x09U && buf[i] != 0x0DU && buf[i] != 0x0AU) i++;
            } else {
                while (i < len && (buf[i] == 0x20U || buf[i] == 0x09U)) i++;
            }
        }
        return i;
    }

    int ci = (mode == OTBPE_PRETOK_QWEN2 || mode == OTBPE_PRETOK_LLAMA3) ? 1 : 0;
    size_t clen = otbpe_match_contraction(buf, pos, len, ci);
    if (clen > 0) return pos + clen;

    uint32_t cp0 = 0;
    size_t w0 = otbpe_next_utf8(buf + pos, len - pos, &cp0);
    int k0 = otbpe_cp_kind(cp0);

    if (k0 == OT_CP_LETTER) {
        size_t cur = pos + w0;
        while (cur < len) {
            uint32_t cp = 0;
            size_t w = otbpe_next_utf8(buf + cur, len - cur, &cp);
            if (otbpe_cp_kind(cp) != OT_CP_LETTER) break;
            cur += w;
        }
        return cur;
    }

    if ((mode == OTBPE_PRETOK_QWEN2 || mode == OTBPE_PRETOK_LLAMA3) && k0 != OT_CP_CRLF && k0 != OT_CP_DIGIT) {
        if (pos + w0 < len) {
            uint32_t cp1 = 0;
            size_t w1 = otbpe_next_utf8(buf + pos + w0, len - (pos + w0), &cp1);
            if (otbpe_cp_kind(cp1) == OT_CP_LETTER) {
                size_t cur = pos + w0 + w1;
                while (cur < len) {
                    uint32_t cp = 0;
                    size_t w = otbpe_next_utf8(buf + cur, len - cur, &cp);
                    if (otbpe_cp_kind(cp) != OT_CP_LETTER) break;
                    cur += w;
                }
                return cur;
            }
        }
    } else if (mode == OTBPE_PRETOK_GPT2 && cp0 == 0x20U && pos + 1 < len) {
        if (otbpe_match_contraction(buf, pos + 1, len, 0) == 0) {
            uint32_t cp1 = 0;
            size_t w1 = otbpe_next_utf8(buf + pos + 1, len - (pos + 1), &cp1);
            int k1 = otbpe_cp_kind(cp1);
            if (k1 == OT_CP_LETTER || k1 == OT_CP_DIGIT) {
                size_t cur = pos + 1 + w1;
                while (cur < len) {
                    uint32_t cp = 0;
                    size_t w = otbpe_next_utf8(buf + cur, len - cur, &cp);
                    if (otbpe_cp_kind(cp) != k1) break;
                    cur += w;
                }
                return cur;
            }
        }
    }

    if (k0 == OT_CP_DIGIT) {
        if (mode == OTBPE_PRETOK_QWEN2) return pos + w0;
        size_t max_d = (mode == OTBPE_PRETOK_LLAMA3) ? 3U : SIZE_MAX;
        size_t cur = pos + w0, cnt = 1;
        while (cur < len && cnt < max_d) {
            uint32_t cp = 0;
            size_t w = otbpe_next_utf8(buf + cur, len - cur, &cp);
            if (otbpe_cp_kind(cp) != OT_CP_DIGIT) break;
            cur += w;
            cnt++;
        }
        return cur;
    }

    if (k0 == OT_CP_OTHER || (cp0 == 0x20U && pos + 1 < len)) {
        size_t start_o = (cp0 == 0x20U) ? (pos + 1) : pos;
        if (start_o < len) {
            uint32_t cpo = 0;
            size_t wo = otbpe_next_utf8(buf + start_o, len - start_o, &cpo);
            if (otbpe_cp_kind(cpo) == OT_CP_OTHER) {
                size_t cur = start_o + wo;
                while (cur < len) {
                    uint32_t cp = 0;
                    size_t w = otbpe_next_utf8(buf + cur, len - cur, &cp);
                    if (otbpe_cp_kind(cp) != OT_CP_OTHER) break;
                    cur += w;
                }
                if (mode == OTBPE_PRETOK_QWEN2 || mode == OTBPE_PRETOK_LLAMA3) {
                    while (cur < len) {
                        uint32_t cp = 0;
                        size_t w = otbpe_next_utf8(buf + cur, len - cur, &cp);
                        if (otbpe_cp_kind(cp) != OT_CP_CRLF) break;
                        cur += w;
                    }
                }
                return cur;
            }
        }
    }

    if (k0 == OT_CP_CRLF || k0 == OT_CP_WS) {
        size_t cur = pos, last_ws_start = pos;
        size_t ws_cnt = 0;
        while (cur < len) {
            uint32_t cp = 0;
            size_t w = otbpe_next_utf8(buf + cur, len - cur, &cp);
            int k = otbpe_cp_kind(cp);
            if (k == OT_CP_CRLF) {
                cur += w;
                while (cur < len) {
                    uint32_t cp2 = 0;
                    size_t w2 = otbpe_next_utf8(buf + cur, len - cur, &cp2);
                    if (otbpe_cp_kind(cp2) != OT_CP_CRLF) break;
                    cur += w2;
                }
                return cur;
            }
            if (k != OT_CP_WS) break;
            last_ws_start = cur;
            ws_cnt++;
            cur += w;
        }
        if (cur == len) return cur;
        if (ws_cnt >= 2) return last_ws_start;
        return cur;
    }

    return pos + w0;
}

#endif
