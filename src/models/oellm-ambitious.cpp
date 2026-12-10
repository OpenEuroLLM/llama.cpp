#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"

// OpenEuroLLM ambitious hybrid (HF model_type oellm_ambitious).
// ref: oellm_autoexp/hf_export/oellm_ambitious/modeling_oellm_ambitious.py
//
// The residual is mHC: n streams [n_embd, n, n_tokens]. Every layer reads x = sum_m pre_m stream_m, runs one block
// and writes streams' = mix^T streams + post (x) out. The blocks:
//   attention: NoPE, qk-norm, GQA, exclusive self attention (XSA) and a sigmoid output gate
//   V layer:   the same attention with its own q / gate / o over the KV cache of an earlier attention layer
//   CKDA:      KDA with a signed per-channel decay; the sign is carried as a running sign on q / k (the gauge), so
//              the delta net op runs on |alpha|
//   MoE:       sigmoid router with a selection bias, clamped SwiGLU experts with a bounded post-activation norm
//   Engram:    hashed n-gram rows (hashed on the host), one gate per stream, a dilated causal conv

uint32_t llama_model_oellm_ambitious::eg_max_order() const {
    uint32_t m = 0;
    for (uint32_t o : eg_orders) {
        m = std::max(m, o);
    }
    return m;
}

int llama_model_oellm_ambitious::eg_index(int il) const {
    int e = 0;
    for (int j = 0; j < il; ++j) {
        e += blocks[j] == BLOCK_ENGRAM;
    }
    return e;
}

void llama_model_oellm_ambitious::load_arch_hparams(llama_model_loader & ml) {
    const uint32_t n_layer = hparams.n_layer();

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    std::vector<uint32_t> bt;
    ml.get_arr(LLM_KV_OELLM_BLOCK_TYPES, bt);
    if (bt.size() != n_layer) {
        throw std::runtime_error("oellm-ambitious: block_types does not match the layer count");
    }
    blocks.assign(bt.begin(), bt.end());

    kv_src.assign(n_layer, -1);
    std::vector<int32_t> src;
    if (ml.get_arr(LLM_KV_OELLM_KV_SHARE_SOURCES, src, false)) {
        GGML_ASSERT(src.size() == n_layer);
        kv_src = src;
    }
    std::array<float, LLAMA_MAX_LAYERS> rg;
    rg.fill(1.0f);
    ml.get_key_or_arr(LLM_KV_OELLM_KV_SHARE_RES_GATE, rg, n_layer, false);
    res_gate.assign(rg.begin(), rg.begin() + n_layer);

    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               mhc_n);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, mhc_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             mhc_eps);
    ml.get_key(LLM_KV_OELLM_XSA_EPS,                        xsa_eps, false);
    ml.get_key(LLM_KV_EMBEDDING_SCALE,                      embd_scale, false);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,      hparams.ssm_d_conv);
    ml.get_key(LLM_KV_KDA_HEAD_DIM,         hparams.n_embd_head_kda);
    ml.get_key(LLM_KV_KDA_HEAD_COUNT,       kda_heads);
    ml.get_key(LLM_KV_KDA_BETA_MAX,         kda_beta_max, false);
    ml.get_key(LLM_KV_KDA_GATE_LOWER_BOUND, kda_lower_bound, false);
    ml.get_key(LLM_KV_KDA_NORM_EPS,         kda_norm_eps, false);
    // n_embd_s() sizes the CKDA state with n_head()
    if (kda_heads != hparams.n_head()) {
        throw std::runtime_error("oellm-ambitious: the CKDA head count must equal the attention head count");
    }

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,  hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,   hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,    hparams.expert_gating_func);
    hparams.expert_weights_norm_eps = 1e-20f;
    ml.get_key(LLM_KV_SWIGLU_CLAMP_EXP, clamp, false);
    for (uint32_t il = 0; il < n_layer; ++il) {
        hparams.swiglu_clamp_exp[il] = clamp;
    }
    ml.get_key(LLM_KV_OELLM_PAB_EXPERTS, hparams.pab_exp,   false);
    ml.get_key(LLM_KV_OELLM_PAB_MLP,     hparams.pab_shexp, false);
    ml.get_key(LLM_KV_OELLM_PAB_FLOOR,   hparams.pab_floor, false);

    // Engram
    if (ml.get_arr(LLM_KV_OELLM_ENGRAM_NGRAM_ORDERS, eg_orders, false)) {
        ml.get_key(LLM_KV_OELLM_ENGRAM_HEAD_COUNT,      eg_heads);
        ml.get_key(LLM_KV_OELLM_ENGRAM_EMBED_DIM,       eg_dim);
        ml.get_key(LLM_KV_OELLM_ENGRAM_CONV_KERNEL,     eg_kernel);
        ml.get_key(LLM_KV_OELLM_ENGRAM_GATE_COUNT,      eg_gates);
        ml.get_key(LLM_KV_OELLM_ENGRAM_QUERY_EPS,       eg_query_eps, false);
        ml.get_key(LLM_KV_OELLM_ENGRAM_SIGN_TABLE_SIZE, eg_sign_n, false);
        ml.get_arr(LLM_KV_OELLM_ENGRAM_TABLE_SIZES,      eg_sizes);
        ml.get_arr(LLM_KV_OELLM_ENGRAM_HASH_MULTIPLIERS, eg_mult);
        ml.get_arr(LLM_KV_OELLM_ENGRAM_SIGN_MULTIPLIERS, eg_sign_mult, false);
        ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP, engram_token_map, false);

        uint32_t n_eg = 0;
        for (uint8_t b : blocks) {
            n_eg += b == BLOCK_ENGRAM;
        }
        const size_t n_mult = (size_t) n_eg * eg_n_lookups() * eg_max_order();
        if (eg_sizes.size() != eg_n_lookups() || eg_mult.size() != n_mult ||
                (!eg_sign_mult.empty() && (eg_sign_mult.size() != n_mult || eg_sign_n == 0)) ||
                (eg_gates != 1 && eg_gates != mhc_n)) {
            throw std::runtime_error("oellm-ambitious: inconsistent Engram metadata");
        }
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        hparams.is_recr_impl[il] = blocks[il] == BLOCK_CKDA || blocks[il] == BLOCK_ENGRAM;
        if (blocks[il] == BLOCK_KVSHARE) {
            if (kv_src[il] < 0 || kv_src[il] >= (int32_t) il || blocks[kv_src[il]] != BLOCK_ATTN) {
                throw std::runtime_error(format("oellm-ambitious: V layer %u reads layer %d, not an earlier attention layer", il, kv_src[il]));
            }
        }
    }

    // the CKDA conv history and the Engram conv history share the recurrent rows
    const uint32_t kda_conv = 3 * (hparams.ssm_d_conv - 1) * kda_heads * hparams.n_embd_head_kda;
    const uint32_t eg_conv  = eg_orders.empty() ? 0 : eg_gates * hparams.n_embd * (eg_kernel - 1) * eg_max_order();
    hparams.engram_conv_state = std::max(kda_conv, eg_conv);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_oellm_ambitious::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n  = mhc_n;
    const int64_t nc = 2*n + n*n;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    ext.assign(n_layer, layer_ext{});

    const int64_t d_kda   = hparams.n_embd_head_kda;
    const int64_t d_inner = kda_heads * d_kda;
    const int64_t d_conv  = hparams.ssm_d_conv;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        auto & e     = ext[i];

        e.mhc_fn    = create_tensor(tn(LLM_TENSOR_MHC_FN,    "weight", i), {n*n_embd, nc}, 0);
        e.mhc_base  = create_tensor(tn(LLM_TENSOR_MHC_BASE,  "weight", i), {nc}, 0);
        e.mhc_scale = create_tensor(tn(LLM_TENSOR_MHC_SCALE, "weight", i), {3}, 0);

        const int64_t n_head_i    = hparams.n_head(i);
        const int64_t n_head_kv_i = hparams.n_head_kv(kv_src[i] >= 0 ? kv_src[i] : i);

        switch (blocks[i]) {
            case BLOCK_ATTN:
                {
                    layer.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM,   "weight", i), {n_embd}, 0);
                    layer.wq          = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), {n_embd, n_embd_head_k*n_head_i}, 0);
                    layer.wk          = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), {n_embd, n_embd_head_k*n_head_kv_i}, 0);
                    layer.wv          = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), {n_embd, n_embd_head_v*n_head_kv_i}, 0);
                    layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), {n_embd_head_v*n_head_i, n_embd}, 0);
                    layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, TENSOR_NOT_REQUIRED);
                    layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, TENSOR_NOT_REQUIRED);
                    e.attn_gate       = create_tensor(tn(LLM_TENSOR_ATTN_GATE,   "weight", i), {n_embd, n_embd_head_v*n_head_i}, TENSOR_NOT_REQUIRED);
                } break;
            case BLOCK_KVSHARE:
                {
                    layer.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM,   "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);
                    layer.wq          = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), {n_embd, n_embd_head_k*n_head_i}, 0);
                    layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), {n_embd_head_v*n_head_i, n_embd}, 0);
                    layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, TENSOR_NOT_REQUIRED);
                    e.attn_gate       = create_tensor(tn(LLM_TENSOR_ATTN_GATE,   "weight", i), {n_embd, n_embd_head_v*n_head_i}, TENSOR_NOT_REQUIRED);
                } break;
            case BLOCK_CKDA:
                {
                    layer.attn_norm  = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
                    layer.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,        "weight", i), {n_embd, d_inner}, 0);
                    layer.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,        "weight", i), {n_embd, d_inner}, 0);
                    layer.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,        "weight", i), {n_embd, d_inner}, 0);
                    layer.ssm_q_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_Q,  "weight", i), {d_conv, d_inner}, 0);
                    layer.ssm_k_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_K,  "weight", i), {d_conv, d_inner}, 0);
                    layer.ssm_v_conv = create_tensor(tn(LLM_TENSOR_SSM_CONV1D_V,  "weight", i), {d_conv, d_inner}, 0);
                    layer.ssm_f_a    = create_tensor(tn(LLM_TENSOR_SSM_F_A,       "weight", i), {n_embd, d_kda}, 0);
                    layer.ssm_f_b    = create_tensor(tn(LLM_TENSOR_SSM_F_B,       "weight", i), {d_kda, d_inner}, 0);
                    layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,      "weight", i), {n_embd, kda_heads}, 0);
                    layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,  i),           {1, kda_heads}, 0);
                    layer.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,        "bias",   i), {d_inner}, 0);
                    layer.ssm_g_a    = create_tensor(tn(LLM_TENSOR_SSM_G_A,       "weight", i), {n_embd, d_kda}, 0);
                    layer.ssm_g_b    = create_tensor(tn(LLM_TENSOR_SSM_G_B,       "weight", i), {d_kda, d_inner}, 0);
                    e.ssm_g_b_b      = create_tensor(tn(LLM_TENSOR_SSM_G_B,       "bias",   i), {d_inner}, TENSOR_NOT_REQUIRED);
                    layer.ssm_o_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM,      "weight", i), {d_kda}, 0);
                    layer.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,      "weight", i), {d_inner, n_embd}, 0);
                } break;
            case BLOCK_MOE:
                {
                    const int64_t n_ff_exp = hparams.n_ff_exp(i);
                    layer.attn_norm       = create_tensor(tn(LLM_TENSOR_ATTN_NORM,       "weight", i), {n_embd}, 0);
                    layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
                    layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
                    layer.ffn_gate_exps   = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
                    layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
                    layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
                    if (hparams.n_ff_shexp > 0) {
                        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, hparams.n_ff_shexp}, 0);
                        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, hparams.n_ff_shexp}, 0);
                        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {hparams.n_ff_shexp, n_embd}, 0);
                    }
                } break;
            case BLOCK_MLP:
                {
                    layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
                    layer.ffn_gate  = create_tensor(tn(LLM_TENSOR_FFN_GATE,  "weight", i), {n_embd, hparams.n_ff(i)}, 0);
                    layer.ffn_up    = create_tensor(tn(LLM_TENSOR_FFN_UP,    "weight", i), {n_embd, hparams.n_ff(i)}, 0);
                    layer.ffn_down  = create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "weight", i), {hparams.n_ff(i), n_embd}, 0);
                } break;
            case BLOCK_ENGRAM:
                {
                    const int64_t mem_dim = (int64_t) eg_dim * eg_n_lookups();
                    const int64_t g       = eg_gates;
                    for (uint32_t l = 0; l < eg_n_lookups(); ++l) {
                        e.eg_tables.push_back(create_tensor(tn(LLM_TENSOR_ENGRAM_TABLE, "weight", i, l), {eg_dim, eg_sizes[l]}, TENSOR_READ_LAZY));
                    }
                    if (!eg_sign_mult.empty()) {
                        e.eg_sign   = create_tensor(tn(LLM_TENSOR_ENGRAM_SIGN,        "weight", i), {eg_dim, eg_sign_n}, 0);
                    }
                    e.eg_key        = create_tensor(tn(LLM_TENSOR_ENGRAM_KEY,         "weight", i), {mem_dim, g*n_embd}, 0);
                    e.eg_value      = create_tensor(tn(LLM_TENSOR_ENGRAM_VALUE,       "weight", i), {mem_dim, n_embd}, 0);
                    e.eg_norm_hid   = create_tensor(tn(LLM_TENSOR_ENGRAM_NORM_HIDDEN, "weight", i), {n_embd, g}, 0);
                    e.eg_norm_key   = create_tensor(tn(LLM_TENSOR_ENGRAM_NORM_KEY,    "weight", i), {n_embd, g}, 0);
                    e.eg_norm_conv  = create_tensor(tn(LLM_TENSOR_ENGRAM_NORM_CONV,   "weight", i), {n_embd}, 0);
                    e.eg_conv       = create_tensor(tn(LLM_TENSOR_ENGRAM_CONV,        "weight", i), {eg_kernel, n_embd}, 0);
                    e.eg_gate_scale = create_tensor(tn(LLM_TENSOR_ENGRAM_GATE_SCALE,  "weight", i), {g}, 0);
                    e.eg_query_mix  = create_tensor(tn(LLM_TENSOR_ENGRAM_QUERY_MIX,   "weight", i), {g}, 0);
                } break;
            default:
                throw std::runtime_error(format("oellm-ambitious: unknown block type %u of layer %d", blocks[i], i));
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_oellm_ambitious::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// rows of the Engram tables, as OellmEngram._rows / OellmEngramV2._sign_rows: shifted = token_map[id] + 1 (0 before the
// sequence start), hash_n = xor_{i<n} shifted[t-i]*mult[i] in int64 arithmetic, row = hash mod size (floor mod) in the
// table of the lookup
void llama_model_oellm_ambitious::engram_rows(int e, const llama_ubatch & ubatch, const std::vector<llama_token> & prev,
        std::vector<int32_t> & rows, std::vector<int32_t> & sign_rows) const {
    const int64_t n_lk   = eg_n_lookups();
    const int64_t n_ord  = eg_max_order();
    const int64_t n_prev = n_ord - 1;
    const uint64_t * mult  = eg_mult.data() + (size_t) e*n_lk*n_ord;
    const uint64_t * smult = eg_sign_mult.empty() ? nullptr : eg_sign_mult.data() + (size_t) e*n_lk*n_ord;

    const auto shifted = [&](llama_token t) -> int64_t {
        if (t < 0) {
            return 0;
        }
        if (!engram_token_map.empty()) {
            // one map per Engram layer
            const size_t n_vocab = engram_token_map.size() / std::max<size_t>(1, eg_mult.size() / ((size_t) n_lk*n_ord));
            GGML_ASSERT((size_t) t < n_vocab);
            t = engram_token_map[(size_t) e*n_vocab + t];
        }
        return (int64_t) t + 1;
    };

    const auto floor_mod = [](uint64_t h, int64_t m) -> int64_t {
        int64_t r = ((int64_t) h) % m;
        return r < 0 ? r + m : r;
    };

    rows.resize(ubatch.n_tokens*n_lk);
    sign_rows.resize(smult ? ubatch.n_tokens*n_lk : 0);

    std::vector<uint64_t> hist(n_ord);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);
        hist[0] = is_embd ? 0 : shifted(ubatch.token[i]);
        for (int64_t s = 1; s < n_ord; ++s) {
            hist[s] = ubatch.pos[i] - s < 0 ? 0 : shifted(prev[i*n_prev + (n_prev - s)]);
        }
        int64_t l = 0;
        for (uint32_t o : eg_orders) {
            for (uint32_t h = 0; h < eg_heads; ++h, ++l) {
                uint64_t hr = 0;
                uint64_t hs = 0;
                for (uint32_t s = 0; s < o; ++s) {
                    hr ^= hist[s]*mult[l*n_ord + s];
                    if (smult) {
                        hs ^= hist[s]*smult[l*n_ord + s];
                    }
                }
                rows[l*ubatch.n_tokens + i] = (int32_t) floor_mod(hr, eg_sizes[l]);
                if (smult) {
                    sign_rows[i*n_lk + l] = (int32_t) floor_mod(hs, eg_sign_n);
                }
            }
        }
    }
}

namespace {

class llm_graph_input_oellm_engram : public llm_graph_input_i {
public:
    llm_graph_input_oellm_engram(const llama_model_oellm_ambitious & model, const llama_kv_cache_context * mctx) :
        model(model), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(mctx != nullptr);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "Engram n-grams do not support tokens shared by several sequences");
        }
        mctx->get_prev_tokens(*ubatch, model.eg_max_order() - 1, prev);

        std::vector<int32_t> r;
        std::vector<int32_t> s;
        for (size_t e = 0; e < rows.size(); ++e) {
            model.engram_rows((int) e, *ubatch, prev, r, s);
            const auto & tables = model.ext[layer[e]].eg_tables;
            for (size_t l = 0; l < tables.size(); ++l) {
                if (model.can_prefetch.count(tables[l])) {
                    llama_prefetch_rows(tables[l], r.data() + l*ubatch->n_tokens, ubatch->n_tokens);
                }
            }
            if (rows[e]->buffer) {
                ggml_backend_tensor_set(rows[e], r.data(), 0, r.size()*sizeof(int32_t));
            }
            if (sign_rows[e] && sign_rows[e]->buffer) {
                ggml_backend_tensor_set(sign_rows[e], s.data(), 0, s.size()*sizeof(int32_t));
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn();
        return rows.empty() || rows[0]->ne[0] == (int64_t) model.eg_n_lookups()*params.ubatch.n_tokens;
    }

    std::vector<ggml_tensor *> rows;      // I32 [n_lookups*n_tokens] per Engram layer
    std::vector<ggml_tensor *> sign_rows;
    std::vector<int>           layer;

    const llama_model_oellm_ambitious & model;
    const llama_kv_cache_context * mctx;

    std::vector<llama_token> prev;
};

}

llama_model_oellm_ambitious::graph::mhc_read llama_model_oellm_ambitious::graph::build_mhc_read(ggml_tensor * streams, int il) {
    const auto & e = am.ext[il];
    const int64_t n  = am.mhc_n;
    const int64_t nt = streams->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, streams, n*n_embd, nt);

    // coefficients from the RMS-normalised streams; the rms is clamped, not regularised
    ggml_tensor * mix = build_lora_mm(e.mhc_fn, flat); // [2n + n*n, T]
    ggml_tensor * r = ggml_sqrt(ctx0, ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, flat)), 1.0f/(n*n_embd)));
    r = ggml_clamp(ctx0, r, am.mhc_eps, INFINITY);
    mix = ggml_div(ctx0, mix, r);

    const size_t es = ggml_element_size(mix);
    auto part = [&](int64_t off, int64_t len, int64_t k) {
        ggml_tensor * p = ggml_cont(ctx0, ggml_view_2d(ctx0, mix, len, nt, mix->nb[1], off*es));
        ggml_tensor * a = ggml_view_1d(ctx0, e.mhc_scale, 1, k*ggml_element_size(e.mhc_scale));
        ggml_tensor * b = ggml_view_1d(ctx0, e.mhc_base, len, off*ggml_element_size(e.mhc_base));
        return ggml_add(ctx0, ggml_mul(ctx0, p, a), b);
    };

    ggml_tensor * pre  = ggml_sigmoid(ctx0, part(0, n, 0));
    ggml_tensor * post = ggml_scale(ctx0, ggml_sigmoid(ctx0, part(n, n, 1)), 2.0f);

    // Sinkhorn of the residual mix comb [dst, src, T] (the converter stores the logits as dst + n*src). The reference
    // normalises in log space; in exp space that is a softmax over dst, then alternate normalisations over src and dst
    ggml_tensor * comb = nullptr;
    if (cparams.fused_dsv4_hc_comb && n == 4) {
        // the DeepSeek V4 kernel with eps = 0 is the same sequence of normalisations
        comb = ggml_dsv4_hc_comb(ctx0, mix, e.mhc_scale, e.mhc_base, 0.0f, (int32_t) am.mhc_iters);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_COMB, comb, il});
    } else {
        comb = ggml_reshape_3d(ctx0, part(2*n, n*n, 2), n, n, nt);
        comb = ggml_soft_max(ctx0, comb);
        for (uint32_t it = 0; it < am.mhc_iters; ++it) {
            if (it > 0) {
                comb = ggml_div(ctx0, comb, ggml_sum_rows(ctx0, comb));
            }
            ggml_tensor * ct = ggml_cont(ctx0, ggml_permute(ctx0, comb, 1, 0, 2, 3)); // [src, dst, T]
            comb = ggml_div(ctx0, comb, ggml_permute(ctx0, ggml_sum_rows(ctx0, ct), 1, 0, 2, 3));
        }
    }
    cb(comb, "mhc_comb", il);

    ggml_tensor * x;
    if (cparams.fused_dsv4_hc_pre && n == 4) {
        x = ggml_dsv4_hc_pre(ctx0, streams, pre);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, x, il});
    } else {
        ggml_tensor * st = ggml_cont(ctx0, ggml_permute(ctx0, streams, 1, 0, 2, 3)); // [n, n_embd, T]
        x = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, st, ggml_reshape_3d(ctx0, pre, n, 1, nt)), n_embd, nt);
    }
    cb(x, "mhc_x", il);

    mhc_read rd;
    rd.x    = x;
    rd.post = post;
    rd.comb = comb;
    return rd;
}

// out: [n_embd, T] (written to every stream) or [n_embd, n, T] (one output per stream)
ggml_tensor * llama_model_oellm_ambitious::graph::build_mhc_write(ggml_tensor * streams, ggml_tensor * out, const mhc_read & rd, bool per_stream, int il) {
    const int64_t n  = am.mhc_n;
    const int64_t nt = streams->ne[2];

    // the V layer's residual gate rho: (1 - rho) streams + rho comb(streams) + post (x) out
    const float rho  = am.blocks[il] == BLOCK_KVSHARE ? am.res_gate[il] : 1.0f;
    const bool  gate = rho != 1.0f;

    if (cparams.fused_dsv4_hc_post && n == 4 && !per_stream && fabsf(rho) > 1e-3f) {
        ggml_tensor * x = gate ? ggml_scale(ctx0, out, 1.0f/rho) : out;
        ggml_tensor * r = ggml_dsv4_hc_post(ctx0, x, streams, rd.post, rd.comb);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, r, il});
        if (gate) {
            r = ggml_add(ctx0, ggml_scale(ctx0, r, rho), ggml_scale(ctx0, streams, 1.0f - rho));
        }
        return r;
    }

    ggml_tensor * st    = ggml_cont(ctx0, ggml_permute(ctx0, streams, 1, 0, 2, 3));                // [src, n_embd, T]
    ggml_tensor * mix   = ggml_cont(ctx0, ggml_permute(ctx0, rd.comb, 1, 0, 2, 3));                // [src, dst, T]
    ggml_tensor * mixed = ggml_mul_mat(ctx0, st, mix);                                             // [n_embd, dst, T]
    if (gate) {
        mixed = ggml_add(ctx0, ggml_scale(ctx0, mixed, rho), ggml_scale(ctx0, streams, 1.0f - rho));
    }

    ggml_tensor * post = ggml_reshape_3d(ctx0, rd.post, 1, n, nt);
    ggml_tensor * w;
    if (per_stream) {
        w = ggml_mul(ctx0, out, post);
    } else {
        w = ggml_mul_mat(ctx0, ggml_reshape_3d(ctx0, out, 1, n_embd, nt), post);
    }
    return ggml_add(ctx0, mixed, w);
}

ggml_tensor * llama_model_oellm_ambitious::graph::build_swiglu_ffn(ggml_tensor * x, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * down, int il) {
    ggml_tensor * g = build_lora_mm(gate, x);
    ggml_tensor * u = build_lora_mm(up, x);
    ggml_tensor * cur = am.clamp > 0.0f ? ggml_swiglu_clamp(ctx0, g, u, am.clamp) : ggml_swiglu_split(ctx0, g, u);
    if (hparams.pab_shexp) {
        ggml_tensor * ms = ggml_mean(ctx0, ggml_sqr(ctx0, cur));
        ms = ggml_clamp(ctx0, ggml_scale_bias(ctx0, ms, 1.0f, hparams.f_norm_rms_eps), hparams.pab_floor*hparams.pab_floor, INFINITY);
        cur = ggml_div(ctx0, cur, ggml_sqrt(ctx0, ms));
    }
    cb(cur, "ffn_act", il);
    return build_lora_mm(down, cur);
}

// o [d, n_head, T], v the token's own values [d, n_head_kv, T]: o - (o.v / (v.v + eps)) v per head, then the gate
ggml_tensor * llama_model_oellm_ambitious::graph::build_xsa_gate(ggml_tensor * o, ggml_tensor * v, ggml_tensor * gate, int il) {
    const int64_t d     = o->ne[0];
    const int64_t nh    = o->ne[1];
    const int64_t nkv   = v->ne[1];
    const int64_t nt    = o->ne[2];
    const int64_t rep   = nh / nkv;

    ggml_tensor * o4 = ggml_reshape_4d(ctx0, o, d, rep, nkv, nt);
    ggml_tensor * v4 = ggml_reshape_4d(ctx0, ggml_cont(ctx0, v), d, 1, nkv, nt);

    ggml_tensor * ov = ggml_sum_rows(ctx0, ggml_mul(ctx0, o4, v4));                 // [1, rep, nkv, T]
    ggml_tensor * vv = ggml_sum_rows(ctx0, ggml_sqr(ctx0, v4));                     // [1, 1, nkv, T]
    ggml_tensor * c  = ggml_div(ctx0, ov, ggml_scale_bias(ctx0, vv, 1.0f, am.xsa_eps));
    o4 = ggml_sub(ctx0, o4, ggml_mul(ctx0, ggml_repeat(ctx0, v4, o4), c));
    cb(o4, "attn_xsa", il);

    ggml_tensor * cur = ggml_reshape_2d(ctx0, o4, d*nh, nt);
    if (gate) {
        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    }
    return cur;
}

ggml_tensor * llama_model_oellm_ambitious::graph::build_ckda_conv(llm_graph_input_rs * inp, ggml_tensor * rows, int64_t qkv,
        ggml_tensor * x, ggml_tensor * w, int64_t d_inner, int il) {
    const int64_t d_conv = hparams.ssm_d_conv;
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_st   = ubatch.n_seq_tokens;
    const int64_t cs     = (d_conv - 1) * d_inner;
    const size_t  es     = ggml_element_size(rows);

    ggml_tensor * conv_states_all = inp->mctx->get_r_l(il);

    ggml_tensor * state  = ggml_view_3d(ctx0, rows, d_conv - 1, d_inner, n_seqs, (d_conv - 1)*es, rows->nb[1], qkv*cs*es);
    ggml_tensor * conv_x = ggml_concat(ctx0, state, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, x, d_inner, n_st, n_seqs)), 0);
    build_conv_state_store(inp, conv_states_all, conv_x, d_conv - 1, ggml_row_size(conv_states_all->type, qkv*cs));

    ggml_tensor * out = ggml_ssm_conv(ctx0, conv_x, ggml_reshape_2d(ctx0, w, d_conv, d_inner)); // no activation (drop_silu)
    return ggml_reshape_4d(ctx0, out, hparams.n_embd_head_kda, am.kda_heads, n_st, n_seqs);
}

ggml_tensor * llama_model_oellm_ambitious::graph::build_ckda(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & layer = model.layers[il];
    const auto & e     = am.ext[il];

    const int64_t K      = hparams.n_embd_head_kda;
    const int64_t H      = am.kda_heads;
    const int64_t d_in   = K*H;
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_st   = ubatch.n_seq_tokens;

    const auto * mctx_cur = inp->mctx;
    ggml_tensor * rows = build_rs(inp, mctx_cur->get_r_l(il), hparams.n_embd_r(), n_seqs);

    ggml_tensor * q = build_ckda_conv(inp, rows, 0, build_lora_mm(layer.wq, x), layer.ssm_q_conv, d_in, il);
    ggml_tensor * k = build_ckda_conv(inp, rows, 1, build_lora_mm(layer.wk, x), layer.ssm_k_conv, d_in, il);
    ggml_tensor * v = build_ckda_conv(inp, rows, 2, build_lora_mm(layer.wv, x), layer.ssm_v_conv, d_in, il);

    // signed gate: u = A (f + dt_bias), a = tanh(u/2), log|alpha| = log(eps + (1 - eps)|a|), sign = a < 0 ? -1 : 1
    ggml_tensor * u = build_lora_mm(layer.ssm_f_b, build_lora_mm(layer.ssm_f_a, x));
    u = ggml_add(ctx0, u, layer.ssm_dt_b);
    u = ggml_reshape_4d(ctx0, u, K, H, n_st, n_seqs);
    u = ggml_mul(ctx0, u, ggml_reshape_4d(ctx0, layer.ssm_a, 1, H, 1, 1));
    ggml_tensor * a = ggml_tanh(ctx0, ggml_scale(ctx0, u, 0.5f));
    const float eps = expf(am.kda_lower_bound);
    ggml_tensor * g = ggml_log(ctx0, ggml_scale_bias(ctx0, ggml_abs(ctx0, a), 1.0f - eps, eps));
    cb(g, "ckda_g", il);

    // gauge: P_t = prod_{u<=t} sign_u within the ubatch, from the parity of the negative signs
    ggml_tensor * neg = ggml_step(ctx0, ggml_neg(ctx0, a));                       // [K, H, T, S]
    ggml_tensor * par = ggml_cont(ctx0, ggml_permute(ctx0, neg, 1, 2, 0, 3));     // [T, K, H, S]
    par = ggml_cumsum(ctx0, par);
    par = ggml_sub(ctx0, par, ggml_scale(ctx0, ggml_floor(ctx0, ggml_scale(ctx0, par, 0.5f)), 2.0f));
    ggml_tensor * P = ggml_scale_bias(ctx0, par, -2.0f, 1.0f);                    // +-1
    P = ggml_cont(ctx0, ggml_permute(ctx0, P, 2, 0, 1, 3));                      // [K, H, T, S]
    cb(P, "ckda_gauge", il);

    q = ggml_l2_norm(ctx0, ggml_mul(ctx0, q, P), 1e-6f);
    k = ggml_l2_norm(ctx0, ggml_mul(ctx0, k, P), 1e-6f);

    ggml_tensor * beta = ggml_sigmoid(ctx0, build_lora_mm(layer.ssm_beta, x));
    if (am.kda_beta_max != 1.0f) {
        beta = ggml_scale(ctx0, beta, am.kda_beta_max);
    }
    beta = ggml_reshape_4d(ctx0, beta, 1, H, n_st, n_seqs);

    ggml_tensor * ssm_states_all = mctx_cur->get_s_l(il);
    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, K, K, H, n_seqs);

    auto attn_out = build_delta_net(q, k, v, g, beta, state);
    ggml_tensor * o = attn_out.first;

    // un-gauge the final state: S = Diag(P_T) S~, P_T the gauge of the last token (key index is ne[0])
    ggml_tensor * p_last = ggml_view_4d(ctx0, P, K, 1, H, n_seqs, P->nb[2], P->nb[1], P->nb[3], (n_st - 1)*P->nb[2]);
    ggml_tensor * new_state = ggml_mul(ctx0, attn_out.second, ggml_cont(ctx0, p_last));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state,
            ggml_view_1d(ctx0, ssm_states_all, hparams.n_embd_s()*n_seqs,
                mctx_cur->get_head()*hparams.n_embd_s()*ggml_element_size(ssm_states_all))));

    // output: RMSNorm(o) * w * sigmoid(g_b(g_a(x)) + bias)
    ggml_tensor * gate = build_lora_mm(layer.ssm_g_b, build_lora_mm(layer.ssm_g_a, x));
    if (e.ssm_g_b_b) {
        gate = ggml_add(ctx0, gate, e.ssm_g_b_b);
    }
    gate = ggml_reshape_3d(ctx0, gate, K, H, n_tokens);
    o = ggml_reshape_3d(ctx0, ggml_cont(ctx0, o), K, H, n_tokens);
    o = ggml_mul(ctx0, ggml_rms_norm(ctx0, o, am.kda_norm_eps), layer.ssm_o_norm);
    o = ggml_mul(ctx0, o, ggml_sigmoid(ctx0, gate));
    return build_lora_mm(layer.wo, ggml_reshape_2d(ctx0, o, d_in, n_tokens));
}

ggml_tensor * llama_model_oellm_ambitious::graph::build_engram(llm_graph_input_rs * inp, ggml_tensor * x, ggml_tensor * streams,
        ggml_tensor * rows, ggml_tensor * sign_rows, int il) {
    const auto & e = am.ext[il];

    const int64_t G      = am.eg_gates;
    const int64_t L      = am.eg_n_lookups();
    const int64_t D      = am.eg_dim;
    const int64_t n_seqs = ubatch.n_seqs;
    const int64_t n_st   = ubatch.n_seq_tokens;

    // one gather per lookup table, then the lookups side by side per token: [D*L, T]
    std::vector<ggml_tensor *> parts;
    for (int64_t l = 0; l < L; ++l) {
        ggml_tensor * r = ggml_view_1d(ctx0, rows, n_tokens, l*n_tokens*ggml_element_size(rows));
        parts.push_back(ggml_get_rows(ctx0, e.eg_tables[l], r));
    }
    while (parts.size() > 1) {
        std::vector<ggml_tensor *> next;
        for (size_t i = 0; i + 1 < parts.size(); i += 2) {
            next.push_back(ggml_concat(ctx0, parts[i], parts[i + 1], 0));
        }
        if (parts.size() % 2) {
            next.push_back(parts.back());
        }
        parts.swap(next);
    }
    ggml_tensor * emb = parts[0];
    if (e.eg_sign) {
        ggml_tensor * sg = ggml_get_rows(ctx0, e.eg_sign, sign_rows); // [D, L*T], lookups inside the token
        emb = ggml_mul(ctx0, emb, ggml_reshape_2d(ctx0, sg, D*L, n_tokens));
    }
    cb(emb, "engram_emb", il);

    ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(e.eg_key, emb), n_embd, G, n_tokens);
    ggml_tensor * v = build_lora_mm(e.eg_value, emb); // [n_embd, T]

    // queries: read + mix (stream - read)
    ggml_tensor * x3 = ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens);
    ggml_tensor * q  = x3;
    if (G > 1) {
        ggml_tensor * mixw = ggml_reshape_3d(ctx0, e.eg_query_mix, 1, G, 1);
        q = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, streams, x3), mixw), x3);
    }

    // gate = <RMSNorm_m(q_m), RMSNorm_m(k_m)> / sqrt(n_embd) * scale_m, signed square root, sigmoid
    ggml_tensor * w = ggml_mul(ctx0, e.eg_norm_hid, e.eg_norm_key);
    ggml_tensor * qn = ggml_rms_norm(ctx0, q, am.eg_query_eps);
    ggml_tensor * kn = ggml_rms_norm(ctx0, k, hparams.f_norm_rms_eps);
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_mul(ctx0, kn, w), qn)); // [1, G, T]
    s = ggml_scale(ctx0, s, 1.0f/sqrtf((float) n_embd));
    s = ggml_mul(ctx0, s, ggml_reshape_3d(ctx0, e.eg_gate_scale, 1, G, 1));
    s = ggml_mul(ctx0, ggml_sgn(ctx0, s), ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY)));
    ggml_tensor * alpha = ggml_sigmoid(ctx0, s);
    cb(alpha, "engram_gate", il);

    // conv input RMSNorm(alpha v) * w_conv from one normalisation of v
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, v, n_embd, 1, n_tokens);
    ggml_tensor * ms = ggml_mean(ctx0, ggml_sqr(ctx0, v3));                                   // [1, 1, T]
    ggml_tensor * bt = ggml_div(ctx0, alpha, ggml_sqrt(ctx0,
                ggml_scale_bias(ctx0, ggml_mul(ctx0, ggml_sqr(ctx0, alpha), ms), 1.0f, hparams.f_norm_rms_eps)));
    ggml_tensor * vrep    = ggml_repeat_4d(ctx0, v3, n_embd, G, n_tokens, 1);
    ggml_tensor * gated   = ggml_mul(ctx0, vrep, alpha);                                      // [n_embd, G, T]
    ggml_tensor * conv_in = ggml_mul(ctx0, ggml_mul(ctx0, vrep, e.eg_norm_conv), bt);

    // causal depthwise conv of dilation max(orders), the streams as channels: [n_hist + n_st, C, S] -> [C, n_st, S]
    const int64_t K      = am.eg_kernel;
    const int64_t dil    = am.eg_max_order();
    const int64_t n_hist = (K - 1)*dil;
    const int64_t C      = G*n_embd;
    ggml_tensor * conv_states_all = inp->mctx->get_r_l(il);
    ggml_tensor * rs = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    ggml_tensor * state  = ggml_view_3d(ctx0, rs, n_hist, C, n_seqs, n_hist*ggml_element_size(rs), rs->nb[1], 0);
    ggml_tensor * conv_x = ggml_concat(ctx0, state, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, conv_in, C, n_st, n_seqs)), 0);
    build_conv_state_store(inp, conv_states_all, conv_x, n_hist, 0);

    ggml_tensor * wc = G > 1 ? ggml_repeat_4d(ctx0, e.eg_conv, K, C, 1, 1) : e.eg_conv; // [K, C]
    ggml_tensor * conv;
    if (cparams.fused_conv_2d_dw) {
        // each channel is an image of one row
        ggml_tensor * img = ggml_reshape_4d(ctx0, conv_x, conv_x->ne[0], 1, C, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, wc, K, 1, 1, C);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});
        conv = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n_st, C, n_seqs)));
    } else {
        ggml_tensor * x2 = ggml_reshape_3d(ctx0, conv_x, conv_x->ne[0], 1, C*n_seqs);
        ggml_tensor * ks = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, K, 1);
        ggml_tensor * im = ggml_im2col(ctx0, ks, x2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * y  = ggml_mul_mat(ctx0, ggml_reshape_3d(ctx0, wc, K, 1, C), ggml_reshape_4d(ctx0, im, K, n_st, C, n_seqs));
        conv = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3)), C, n_st, n_seqs);
    }
    conv = ggml_reshape_3d(ctx0, ggml_silu(ctx0, conv), n_embd, G, n_tokens);

    ggml_tensor * out = ggml_add(ctx0, conv, gated);
    cb(out, "engram_out", il);
    return out;
}

llama_model_oellm_ambitious::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params), am(static_cast<const llama_model_oellm_ambitious &>(model)) {

    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == ubatch.n_seq_tokens*ubatch.n_seqs);
    GGML_ASSERT(!cparams.rs_replay && cparams.n_rs_seq == 0);

    const int64_t n  = am.mhc_n;
    const int64_t dh = hparams.n_embd_head_k();

    ggml_tensor * x = build_inp_embd(model.tok_embd);
    if (am.embd_scale != 1.0f) {
        x = ggml_scale(ctx0, x, am.embd_scale);
    }

    auto * inp_hyb  = build_inp_mem_hybrid();
    auto * inp_attn = inp_hyb->get_attn();
    auto * inp_rs   = inp_hyb->get_recr();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Engram rows, hashed on the host
    std::vector<ggml_tensor *> eg_rows(n_layer, nullptr);
    std::vector<ggml_tensor *> eg_sign(n_layer, nullptr);
    {
        auto inp_eg = std::make_unique<llm_graph_input_oellm_engram>(am, inp_hyb->mctx->get_attn());
        for (int il = 0; il < n_layer; ++il) {
            if (am.blocks[il] != BLOCK_ENGRAM) {
                continue;
            }
            const int64_t nr = (int64_t) am.eg_n_lookups()*n_tokens;
            eg_rows[il] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, nr);
            ggml_set_input(eg_rows[il]);
            if (am.ext[il].eg_sign) {
                eg_sign[il] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, nr);
                ggml_set_input(eg_sign[il]);
            }
            inp_eg->rows.push_back(eg_rows[il]);
            inp_eg->sign_rows.push_back(eg_sign[il]);
            inp_eg->layer.push_back(il);
        }
        res->add_input(std::move(inp_eg));
    }

    ggml_tensor * streams = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, n_embd, 1, n_tokens), n_embd, n, n_tokens, 1);

    // the token's own values of each attention layer, for the XSA of the V layers that read it
    std::vector<ggml_tensor *> vcur(n_layer, nullptr);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const auto & e     = am.ext[il];
        const int    kind  = am.blocks[il];

        mhc_read rd = build_mhc_read(streams, il);

        ggml_tensor * cur = rd.x;
        if (layer.attn_norm) {
            cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }

        ggml_tensor * out = nullptr;
        switch (kind) {
            case BLOCK_ATTN:
                {
                    const int64_t nh  = hparams.n_head(il);
                    const int64_t nkv = hparams.n_head_kv(il);
                    ggml_tensor * Q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), dh, nh,  n_tokens);
                    ggml_tensor * K = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, cur), dh, nkv, n_tokens);
                    ggml_tensor * V = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, cur), dh, nkv, n_tokens);
                    if (layer.attn_q_norm) {
                        Q = build_norm(Q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
                        K = build_norm(K, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
                    }
                    vcur[il] = V;
                    ggml_tensor * o = build_attn(inp_attn, nullptr, nullptr, Q, K, V, nullptr, nullptr, nullptr, 1.0f/sqrtf((float) dh), il);
                    o = ggml_reshape_3d(ctx0, o, dh, nh, n_tokens);
                    ggml_tensor * gate = e.attn_gate ? build_lora_mm(e.attn_gate, cur) : nullptr;
                    out = build_lora_mm(layer.wo, build_xsa_gate(o, V, gate, il));
                } break;
            case BLOCK_KVSHARE:
                {
                    const int src = am.kv_src[il];
                    const int64_t nh = hparams.n_head(il);
                    ggml_tensor * Q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur), dh, nh, n_tokens);
                    if (layer.attn_q_norm) {
                        Q = build_norm(Q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
                    }
                    const auto * mctx_kv = inp_attn->mctx;
                    // a rotated (quantized) KV cache: the queries take the keys' rotation, the output undoes the values'
                    if (inp_attn->self_k_rot[src]) {
                        Q = llama_mul_mat_hadamard(ctx0, Q, inp_attn->self_k_rot[src]);
                    }
                    ggml_tensor * Kc = mctx_kv->get_k(ctx0, src);
                    ggml_tensor * Vc = mctx_kv->get_v(ctx0, src);
                    ggml_tensor * o = build_attn_mha(Q, Kc, Vc, inp_attn->self_attn_mask.raw, inp_attn->self_attn_mask.rows,
                            nullptr, nullptr, nullptr, nullptr, 0, 1.0f/sqrtf((float) dh), il,
                            mctx_kv->get_k_scale(src), mctx_kv->get_v_scale(src));
                    if (inp_attn->self_v_rot[src]) {
                        o = llama_mul_mat_hadamard(ctx0, o, inp_attn->self_v_rot[src]);
                    }
                    o = ggml_reshape_3d(ctx0, o, dh, nh, n_tokens);
                    ggml_tensor * gate = e.attn_gate ? build_lora_mm(e.attn_gate, cur) : nullptr;
                    out = build_lora_mm(layer.wo, build_xsa_gate(o, vcur[src], gate, il));
                } break;
            case BLOCK_CKDA:
                out = build_ckda(inp_rs, cur, il);
                break;
            case BLOCK_MOE:
                {
                    out = build_moe_ffn(cur,
                            layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
                            layer.ffn_exp_probs_b, n_expert, n_expert_used, LLM_FFN_SILU, hparams.expert_weights_norm,
                            hparams.expert_weights_scale, (llama_expert_gating_func_type) hparams.expert_gating_func, il);
                    if (layer.ffn_up_shexp) {
                        out = ggml_add(ctx0, out, build_swiglu_ffn(cur, layer.ffn_up_shexp, layer.ffn_gate_shexp, layer.ffn_down_shexp, il));
                    }
                } break;
            case BLOCK_MLP:
                out = build_swiglu_ffn(cur, layer.ffn_up, layer.ffn_gate, layer.ffn_down, il);
                break;
            case BLOCK_ENGRAM:
                out = build_engram(inp_rs, rd.x, streams, eg_rows[il], eg_sign[il], il);
                break;
            default:
                GGML_ABORT("unknown block");
        }
        cb(out, "block_out", il);

        streams = build_mhc_write(streams, out, rd, kind == BLOCK_ENGRAM && am.eg_gates > 1, il);
        cb(streams, "l_out", il);
    }

    // the stream mean, then the final norm
    ggml_tensor * st = ggml_cont(ctx0, ggml_permute(ctx0, streams, 1, 0, 2, 3)); // [n, n_embd, T]
    ggml_tensor * cur = ggml_scale(ctx0, ggml_reshape_2d(ctx0, ggml_sum_rows(ctx0, st), n_embd, n_tokens), 1.0f/n);
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
