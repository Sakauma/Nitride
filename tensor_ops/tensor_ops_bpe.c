#include <stdio.h>
#include "tensor_ops_internal.h"
#include "internal/otbpe_format.h"
#include "internal/otbpe_pretok.h"

typedef struct { uint64_t key; int32_t merged_id; int32_t rank; int used; } BPEMergeSlot;
typedef struct { uint64_t hash; int32_t token_id; int used; } BPEStrSlot;

typedef struct {
    uint32_t vocab_size, num_merges, pretok_mode;
    int32_t bos_id, eos_id, unk_id, pad_id;
    OTBPETokenEntry* tokens;
    uint8_t* str_pool;
    size_t str_pool_bytes;
    int32_t byte_to_id[256];
    int32_t* special_ids;
    int num_specials;
    BPEMergeSlot* merge_ht;
    size_t merge_ht_mask;
    BPEStrSlot* str_ht;
    size_t str_ht_mask;
} OTBPEContext;

static inline uint64_t bpe_fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

static inline uint64_t bpe_pair_hash(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33;
    return k;
}

void otbpe_destroy(void* handle) {
    if (!handle) return;
    OTBPEContext* ctx = (OTBPEContext*)handle;
    free(ctx->str_ht); free(ctx->merge_ht); free(ctx->special_ids);
    free(ctx->str_pool); free(ctx->tokens); free(ctx);
}

void* otbpe_load_buffer(const void* data, size_t size) {
    if (!data || size < sizeof(OTBPEFileHeader)) return NULL;
    const uint8_t* base = (const uint8_t*)data;
    OTBPEFileHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, OTBPE_MAGIC, 7) != 0 || hdr.version != OTBPE_VERSION) return NULL;
    if (hdr.vocab_size == 0 || hdr.vocab_size > 2097152U || hdr.num_merges > 4194304U) return NULL;

    size_t off = sizeof(OTBPEFileHeader);
    size_t tok_bytes = (size_t)hdr.vocab_size * sizeof(OTBPETokenEntry);
    size_t mrg_bytes = (size_t)hdr.num_merges * sizeof(OTBPEMergeEntry);
    if (size < off + tok_bytes + mrg_bytes + (size_t)hdr.string_pool_bytes) return NULL;

    OTBPEContext* ctx = (OTBPEContext*)calloc(1, sizeof(OTBPEContext));
    if (!ctx) return NULL;
    ctx->vocab_size = hdr.vocab_size; ctx->num_merges = hdr.num_merges;
    ctx->pretok_mode = (hdr.flags >> OTBPE_PRETOK_SHIFT) & OTBPE_PRETOK_MASK;
    ctx->bos_id = hdr.bos_id; ctx->eos_id = hdr.eos_id;
    ctx->unk_id = hdr.unk_id; ctx->pad_id = hdr.pad_id;
    ctx->str_pool_bytes = (size_t)hdr.string_pool_bytes;
    for (int i = 0; i < 256; ++i) ctx->byte_to_id[i] = -1;

    ctx->tokens = (OTBPETokenEntry*)malloc(tok_bytes);
    ctx->str_pool = (uint8_t*)malloc(ctx->str_pool_bytes > 0 ? ctx->str_pool_bytes : 1);
    size_t m_cap = 16, s_cap = 16;
    while (m_cap < (size_t)hdr.num_merges * 2U + 16U) m_cap <<= 1;
    while (s_cap < (size_t)hdr.vocab_size * 2U + 16U) s_cap <<= 1;
    ctx->merge_ht = (BPEMergeSlot*)calloc(m_cap, sizeof(BPEMergeSlot));
    ctx->merge_ht_mask = m_cap - 1;
    ctx->str_ht = (BPEStrSlot*)calloc(s_cap, sizeof(BPEStrSlot));
    ctx->str_ht_mask = s_cap - 1;
    if (!ctx->tokens || !ctx->str_pool || !ctx->merge_ht || !ctx->str_ht) { otbpe_destroy(ctx); return NULL; }

    memcpy(ctx->tokens, base + off, tok_bytes); off += tok_bytes;
    const uint8_t* merges_ptr = base + off; off += mrg_bytes;
    if (ctx->str_pool_bytes > 0) memcpy(ctx->str_pool, base + off, ctx->str_pool_bytes);

    int sp_cnt = 0;
    for (uint32_t i = 0; i < hdr.vocab_size; ++i) {
        OTBPETokenEntry* te = &ctx->tokens[i];
        if ((size_t)te->str_offset + (size_t)te->str_len > ctx->str_pool_bytes) { otbpe_destroy(ctx); return NULL; }
        if (te->byte_val >= 0 && te->byte_val < 256 && ctx->byte_to_id[te->byte_val] < 0) ctx->byte_to_id[te->byte_val] = (int32_t)i;
        if ((te->token_flags & OTBPE_TOKEN_FLAG_SPECIAL) && te->str_len > 0) {
            sp_cnt++;
        } else if (te->str_len > 0) {
            const uint8_t* sp = ctx->str_pool + te->str_offset;
            uint64_t hv = bpe_fnv1a(sp, te->str_len);
            size_t slot = (size_t)hv & ctx->str_ht_mask;
            while (ctx->str_ht[slot].used) {
                int32_t eid = ctx->str_ht[slot].token_id;
                if (ctx->str_ht[slot].hash == hv && ctx->tokens[eid].str_len == te->str_len &&
                    memcmp(ctx->str_pool + ctx->tokens[eid].str_offset, sp, te->str_len) == 0) break;
                slot = (slot + 1) & ctx->str_ht_mask;
            }
            if (!ctx->str_ht[slot].used) {
                ctx->str_ht[slot].used = 1; ctx->str_ht[slot].hash = hv; ctx->str_ht[slot].token_id = (int32_t)i;
                if (te->str_len == 1 && ctx->byte_to_id[sp[0]] < 0) ctx->byte_to_id[sp[0]] = (int32_t)i;
            }
        }
    }

    if (sp_cnt > 0) {
        ctx->special_ids = (int32_t*)malloc((size_t)sp_cnt * sizeof(int32_t));
        if (!ctx->special_ids) { otbpe_destroy(ctx); return NULL; }
        int k = 0;
        for (uint32_t i = 0; i < hdr.vocab_size; ++i) {
            if ((ctx->tokens[i].token_flags & OTBPE_TOKEN_FLAG_SPECIAL) && ctx->tokens[i].str_len > 0) ctx->special_ids[k++] = (int32_t)i;
        }
        ctx->num_specials = k;
        for (int i = 0; i < k - 1; ++i) {
            for (int j = i + 1; j < k; ++j) {
                uint16_t la = ctx->tokens[ctx->special_ids[i]].str_len;
                uint16_t lb = ctx->tokens[ctx->special_ids[j]].str_len;
                if (lb > la || (lb == la && ctx->special_ids[j] < ctx->special_ids[i])) {
                    int32_t tmp = ctx->special_ids[i]; ctx->special_ids[i] = ctx->special_ids[j]; ctx->special_ids[j] = tmp;
                }
            }
        }
    }

    for (uint32_t m = 0; m < hdr.num_merges; ++m) {
        OTBPEMergeEntry me;
        memcpy(&me, merges_ptr + (size_t)m * sizeof(OTBPEMergeEntry), sizeof(OTBPEMergeEntry));
        if (me.left_id < 0 || me.right_id < 0 || me.merged_id < 0) continue;
        uint64_t key = ((uint64_t)(uint32_t)me.left_id << 32) | (uint64_t)(uint32_t)me.right_id;
        size_t slot = (size_t)bpe_pair_hash(key) & ctx->merge_ht_mask;
        while (ctx->merge_ht[slot].used && ctx->merge_ht[slot].key != key) slot = (slot + 1) & ctx->merge_ht_mask;
        if (!ctx->merge_ht[slot].used || me.rank < ctx->merge_ht[slot].rank) {
            ctx->merge_ht[slot].used = 1; ctx->merge_ht[slot].key = key;
            ctx->merge_ht[slot].merged_id = me.merged_id; ctx->merge_ht[slot].rank = me.rank;
        }
    }
    return ctx;
}

void* otbpe_load_file(const char* path) {
    if (!path) return NULL;
    FILE* fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long fsz = ftell(fp);
    if (fsz <= 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t* buf = (uint8_t*)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)fsz, fp);
    fclose(fp);
    void* h = (nr == (size_t)fsz) ? otbpe_load_buffer(buf, (size_t)fsz) : NULL;
    free(buf);
    return h;
}

int otbpe_vocab_size(const void* handle) { return handle ? (int)((const OTBPEContext*)handle)->vocab_size : 0; }
int otbpe_bos_id(const void* handle) { return handle ? ((const OTBPEContext*)handle)->bos_id : -1; }
int otbpe_eos_id(const void* handle) { return handle ? ((const OTBPEContext*)handle)->eos_id : -1; }
int otbpe_pretok_mode(const void* handle) { return handle ? (int)((const OTBPEContext*)handle)->pretok_mode : 0; }

static inline int bpe_lookup_merge(const OTBPEContext* ctx, int32_t l, int32_t r, int32_t* out_mid, int32_t* out_rank) {
    uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint64_t)(uint32_t)r;
    size_t slot = (size_t)bpe_pair_hash(key) & ctx->merge_ht_mask;
    while (ctx->merge_ht[slot].used) {
        if (ctx->merge_ht[slot].key == key) { *out_mid = ctx->merge_ht[slot].merged_id; *out_rank = ctx->merge_ht[slot].rank; return 1; }
        slot = (slot + 1) & ctx->merge_ht_mask;
    }
    return 0;
}

static int bpe_encode_piece(const OTBPEContext* ctx, const uint8_t* piece, size_t len, int32_t* out_ids, int max_ids, int cur_cnt) {
    if (len == 0) return cur_cnt;
    uint64_t hv = bpe_fnv1a(piece, len);
    size_t slot = (size_t)hv & ctx->str_ht_mask;
    while (ctx->str_ht[slot].used) {
        int32_t tid = ctx->str_ht[slot].token_id;
        if (ctx->str_ht[slot].hash == hv && ctx->tokens[tid].str_len == len &&
            memcmp(ctx->str_pool + ctx->tokens[tid].str_offset, piece, len) == 0) {
            if (out_ids && cur_cnt < max_ids) out_ids[cur_cnt] = tid;
            return cur_cnt + 1;
        }
        slot = (slot + 1) & ctx->str_ht_mask;
    }

    int32_t stack_seq[256];
    int32_t* seq = (len <= 256) ? stack_seq : (int32_t*)malloc(len * sizeof(int32_t));
    if (!seq) return cur_cnt;
    int n = 0;
    for (size_t i = 0; i < len; ++i) {
        int32_t bid = ctx->byte_to_id[piece[i]];
        seq[n++] = (bid >= 0) ? bid : ((ctx->unk_id >= 0) ? ctx->unk_id : 0);
    }

    while (n >= 2) {
        int best_pos = -1;
        int32_t best_rank = INT32_MAX, best_mid = -1;
        for (int i = 0; i < n - 1; ++i) {
            int32_t mid = -1, rnk = 0;
            if (bpe_lookup_merge(ctx, seq[i], seq[i + 1], &mid, &rnk) && rnk < best_rank) {
                best_rank = rnk; best_pos = i; best_mid = mid;
            }
        }
        if (best_pos < 0) break;
        seq[best_pos] = best_mid;
        for (int i = best_pos + 1; i < n - 1; ++i) seq[i] = seq[i + 1];
        n--;
    }
    for (int i = 0; i < n; ++i) {
        if (out_ids && cur_cnt < max_ids) out_ids[cur_cnt] = seq[i];
        cur_cnt++;
    }
    if (seq != stack_seq) free(seq);
    return cur_cnt;
}

static int bpe_encode_ordinary_span(const OTBPEContext* ctx, const uint8_t* buf, size_t len, int32_t* out_ids, int max_ids, int cnt) {
    size_t i = 0;
    while (i < len) {
        size_t nxt = otbpe_next_pretok_piece(buf, i, len, ctx->pretok_mode);
        if (nxt <= i) nxt = i + 1;
        cnt = bpe_encode_piece(ctx, buf + i, nxt - i, out_ids, max_ids, cnt);
        i = nxt;
    }
    return cnt;
}

int otbpe_encode(const void* handle, const char* text_utf8, size_t text_len,
                 int add_bos, int add_eos, int32_t* out_ids, int max_ids) {
    const OTBPEContext* ctx = (const OTBPEContext*)handle;
    if (!ctx) return -1;
    int cnt = 0;
    if (add_bos && ctx->bos_id >= 0) {
        if (out_ids && cnt < max_ids) out_ids[cnt] = ctx->bos_id;
        cnt++;
    }
    const uint8_t* raw = (const uint8_t*)(text_utf8 ? text_utf8 : "");
    size_t seg_start = 0, pos = 0;
    while (pos < text_len) {
        int matched_sp = -1;
        uint16_t sp_len = 0;
        for (int s = 0; s < ctx->num_specials; ++s) {
            int32_t sid = ctx->special_ids[s];
            uint16_t sl = ctx->tokens[sid].str_len;
            if (pos + sl <= text_len && memcmp(raw + pos, ctx->str_pool + ctx->tokens[sid].str_offset, sl) == 0) {
                matched_sp = sid; sp_len = sl; break;
            }
        }
        if (matched_sp >= 0) {
            if (pos > seg_start) cnt = bpe_encode_ordinary_span(ctx, raw + seg_start, pos - seg_start, out_ids, max_ids, cnt);
            if (out_ids && cnt < max_ids) out_ids[cnt] = matched_sp;
            cnt++; pos += sp_len; seg_start = pos;
        } else {
            pos++;
        }
    }
    if (text_len > seg_start) cnt = bpe_encode_ordinary_span(ctx, raw + seg_start, text_len - seg_start, out_ids, max_ids, cnt);
    if (add_eos && ctx->eos_id >= 0) {
        if (out_ids && cnt < max_ids) out_ids[cnt] = ctx->eos_id;
        cnt++;
    }
    return cnt;
}

size_t otbpe_decode(const void* handle, const int32_t* ids, int num_ids,
                    int skip_special, char* out_utf8, size_t max_bytes) {
    const OTBPEContext* ctx = (const OTBPEContext*)handle;
    if (!ctx || (!ids && num_ids > 0)) return 0;
    size_t written = 0;
    for (int i = 0; i < num_ids; ++i) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= ctx->vocab_size) continue;
        const OTBPETokenEntry* te = &ctx->tokens[id];
        if (skip_special && (te->token_flags & OTBPE_TOKEN_FLAG_SPECIAL)) continue;
        if (out_utf8 && max_bytes > 1 && written < max_bytes - 1) {
            size_t avail = (max_bytes - 1) - written;
            size_t cp = (te->str_len < avail) ? te->str_len : avail;
            memcpy(out_utf8 + written, ctx->str_pool + te->str_offset, cp);
        }
        written += te->str_len;
    }
    if (out_utf8 && max_bytes > 0) {
        out_utf8[(written < max_bytes - 1) ? written : (max_bytes - 1)] = '\0';
    }
    return written;
}

int otbpe_token_bytes(const void* handle, int32_t token_id, const char** out_bytes, int* out_is_special) {
    const OTBPEContext* ctx = (const OTBPEContext*)handle;
    if (!ctx || token_id < 0 || (uint32_t)token_id >= ctx->vocab_size) return -1;
    const OTBPETokenEntry* te = &ctx->tokens[token_id];
    if (out_bytes) *out_bytes = (const char*)(ctx->str_pool + te->str_offset);
    if (out_is_special) *out_is_special = (te->token_flags & OTBPE_TOKEN_FLAG_SPECIAL) ? 1 : 0;
    return (int)te->str_len;
}
