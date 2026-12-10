from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, ModelBase, TextModel, gguf, logger

# block kinds, as llama_model_oellm_ambitious::block_kind
BLOCK_KIND = {"attention": 0, "ckda": 1, "moe": 2, "engram": 3, "kvshare": 4, "mlp": 5}

T = gguf.MODEL_TENSOR


@ModelBase.register("OellmAmbitiousForCausalLM")
class OellmAmbitiousModel(TextModel):
    """OpenEuroLLM ambitious hybrid: mHC residual, gated NoPE XSA attention, CKDA, MoE, Engram, V layers.

    The HF reference is the export's modeling_oellm_ambitious.py. Supported: residual "mhc", expert-bias routing,
    CKDA with gate signed_sigmoid2 and no silu, Engram with conv pre-norm and signed-sqrt gate. Routed experts may be
    stored as E4M3 tiles with one scale per 128 elements (the export's fp8 experts): they are dequantized as the HF
    model does (fp32 product, rounded to bf16). Page-sparse attention is run dense."""

    model_arch = gguf.MODEL_ARCH.OELLM_AMBITIOUS

    def __init__(self, dir_model, *args, **kwargs):
        hp = kwargs.get("hparams") or ModelBase.load_hparams(dir_model, False)
        hp = dict(hp)
        hp["num_hidden_layers"] = len(hp["block_types"])
        kwargs["hparams"] = hp
        super().__init__(dir_model, *args, **kwargs)
        self._buf: dict[tuple[int, str], dict[str, Tensor]] = {}
        self._token_maps: dict[int, list[int]] = {}
        self._check_supported()

    # ------------------------------------------------------------------ config
    def _check_supported(self):
        hp = self.hparams
        bad = []
        if hp.get("residual", "mhc") != "mhc":
            bad.append(f"residual={hp.get('residual')}")
        if hp.get("router_balancing", "expert_bias") != "expert_bias":
            bad.append(f"router_balancing={hp.get('router_balancing')}")
        if hp.get("rope_theta") is not None:
            bad.append("rope_theta (RoPE attention)")
        if hp.get("attention_head_temperature"):
            bad.append("attention_head_temperature")
        if hp.get("embedding_norm"):
            bad.append("embedding_norm")
        if hp.get("post_act_norm_smooth"):
            bad.append("post_act_norm_smooth")
        if hp.get("layernorm_zero_centered_gamma"):
            bad.append("layernorm_zero_centered_gamma")
        if hp.get("ckda_branch_serial"):
            bad.append("ckda_branch_serial")
        unk = sorted(set(hp["block_types"]) - set(BLOCK_KIND))
        if unk:
            bad.append(f"block types {unk}")
        if "engram" in hp["block_types"] and not hp.get("engram_conv_prenorm"):
            bad.append("engram without conv pre-norm")
        if "engram" in hp["block_types"] and not hp.get("engram_gate_signed_sqrt"):
            bad.append("engram without the signed-sqrt gate")
        if hp.get("engram_table_dtype") == "fp8":
            bad.append("fp8 Engram tables")
        fla = (hp.get("fla_layer") or {}).get("kwargs", {})
        if "ckda" in hp["block_types"]:
            want = {"gate": "signed_sigmoid2", "output_gate": "lowrank"}
            for k, v in want.items():
                if fla.get(k, v) != v:
                    bad.append(f"CKDA {k}={fla.get(k)}")
            if not fla.get("drop_silu"):
                bad.append("CKDA with silu")
            if fla.get("num_v_heads") not in (None, fla.get("num_heads")) or fla.get("expand_v", 1) != 1:
                bad.append("CKDA value heads")
            if fla.get("xsa") or fla.get("forget_offset", 0.0) or fla.get("conv_bias") or fla.get("use_short_conv") is False:
                bad.append("CKDA xsa / forget_offset / conv_bias / no short conv")
            if fla.get("beta_init_style", "standard") != "standard":
                bad.append("CKDA beta bias")
        if bad:
            raise NotImplementedError(f"oellm_ambitious: unsupported options: {', '.join(bad)}")

    def set_vocab(self):
        self._set_vocab_sentencepiece()
        self.gguf_writer.add_add_space_prefix(False)

    def set_gguf_parameters(self):
        hp = self.hparams
        arch = gguf.MODEL_ARCH_NAMES[self.model_arch]
        blocks = hp["block_types"]
        n = len(blocks)
        w = self.gguf_writer

        w.add_block_count(n)
        w.add_context_length(int(min(hp.get("max_position_embeddings") or 1 << 20, 1 << 20)))
        w.add_embedding_length(hp["hidden_size"])
        w.add_layer_norm_rms_eps(hp["rms_norm_eps"])
        nh, nkv = hp["num_attention_heads"], hp["num_key_value_heads"]
        w.add_head_count(nh)
        w.add_head_count_kv([nkv if b == "attention" else 0 for b in blocks])
        w.add_key_length(hp["head_dim"])
        w.add_value_length(hp["head_dim"])
        w.add_file_type(self.ftype)
        if hp.get("mlp_intermediate_size"):
            w.add_feed_forward_length(hp["mlp_intermediate_size"])

        w.add_key_value(f"{arch}.block_types", [BLOCK_KIND[b] for b in blocks], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
        src = {int(k): int(v) for k, v in (hp.get("kv_share_sources") or {}).items()}
        w.add_key_value(f"{arch}.kv_share.sources", [src.get(i, -1) for i in range(n)], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)
        rg = {int(k): float(v) for k, v in (hp.get("kv_share_res_gate") or {}).items()}
        w.add_key_value(f"{arch}.kv_share.res_gate", [rg.get(i, 1.0) for i in range(n)], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.FLOAT32)
        w.add_float32(f"{arch}.attention.xsa_eps", float(hp.get("xsa_eps", 1e-6)) if hp.get("exclusive_self_attention", True) else 0.0)
        if not hp.get("exclusive_self_attention", True):
            raise NotImplementedError("oellm_ambitious: attention without XSA")
        if not hp.get("qk_layernorm", True) or not hp.get("attention_output_gate", True):
            logger.warning("attention without qk-norm / output gate: the optional tensors are absent")
        if (hp.get("embedding_multiplier") or 1.0) != 1.0:
            w.add_float32(f"{arch}.embedding_scale", float(hp["embedding_multiplier"]))

        # mHC
        w.add_uint32(f"{arch}.hyper_connection.count", hp["mhc_expansion_rate"])
        w.add_uint32(f"{arch}.hyper_connection.sinkhorn_iterations", hp["mhc_sinkhorn_iters"])
        w.add_float32(f"{arch}.hyper_connection.epsilon", float(hp["mhc_eps"]))

        # CKDA
        fla = (hp.get("fla_layer") or {}).get("kwargs", {})
        w.add_uint32(f"{arch}.ssm.conv_kernel", fla.get("conv_size", 4))
        w.add_uint32(f"{arch}.kda.head_dim", fla.get("head_dim", hp["head_dim"]))
        w.add_uint32(f"{arch}.kda.head_count", fla.get("num_heads", nh))
        w.add_float32(f"{arch}.kda.beta_max", 2.0 if fla.get("allow_neg_eigval") else 1.0)
        w.add_float32(f"{arch}.kda.gate_lower_bound", float(fla.get("lower_bound", -5.0)))
        w.add_float32(f"{arch}.kda.norm_eps", float(fla.get("norm_eps", 1e-5)))

        # MoE
        if "moe" in blocks:
            w.add_expert_count(hp["num_experts"])
            w.add_expert_used_count(hp["num_experts_per_tok"])
            w.add_expert_feed_forward_length(hp["moe_intermediate_size"])
            w.add_expert_shared_feed_forward_length(hp.get("shared_expert_intermediate_size") or 0)
            w.add_expert_weights_scale(float(hp.get("router_scaling_factor", 1.0)))
            w.add_expert_weights_norm(hp["num_experts_per_tok"] > 1)
            w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        if hp.get("activation_clamp_value"):
            w.add_float32(f"{arch}.swiglu_clamp_exp", float(hp["activation_clamp_value"]))
        w.add_bool(f"{arch}.post_act_norm.experts", bool(hp.get("moe_expert_post_act_norm")))
        w.add_bool(f"{arch}.post_act_norm.mlp", bool(hp.get("mlp_post_act_norm")))
        w.add_float32(f"{arch}.post_act_norm.floor", float(hp.get("post_act_norm_floor", 0.0)))

        # Engram
        if "engram" in blocks:
            orders = list(hp["engram_ngram_orders"])
            heads = hp["engram_num_heads"]
            mo = max(orders)
            eg = [i for i, b in enumerate(blocks) if b == "engram"]
            w.add_key_value(f"{arch}.engram.ngram_orders", orders, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
            w.add_uint32(f"{arch}.engram.head_count", heads)
            w.add_uint32(f"{arch}.engram.embed_dim", hp["engram_embed_dim"])
            w.add_uint32(f"{arch}.engram.conv_kernel", hp["engram_conv_kernel_size"])
            w.add_uint32(f"{arch}.engram.gate_count", hp["mhc_expansion_rate"] if hp.get("engram_branch_gates") else 1)
            qeps = hp.get("engram_gate_query_eps")
            w.add_float32(f"{arch}.engram.query_eps", float(hp["rms_norm_eps"] if qeps is None else qeps))
            sizes = list(hp["engram_table_sizes"])
            assert len(sizes) == len(orders) * heads
            w.add_key_value(f"{arch}.engram.table_sizes", sizes, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)

            def flat(mults):
                out = []
                for i in eg:
                    rows = mults[str(i)]
                    assert len(rows) == len(sizes)
                    for row in rows:
                        r = [int(a) for a in row] + [0] * mo
                        out += [a & 0xFFFFFFFFFFFFFFFF for a in r[:mo]]
                return out

            w.add_key_value(f"{arch}.engram.hash_multipliers", flat(hp["engram_hash_multipliers"]),
                            gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
            if hp.get("engram_sign_hash"):
                w.add_uint32(f"{arch}.engram.sign_table_size", hp["engram_sign_table_size"])
                w.add_key_value(f"{arch}.engram.sign_multipliers", flat(hp["engram_sign_multipliers"]),
                                gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)

    # ------------------------------------------------------------------ tensors
    def tensor_force_quant(self, name, new_name, bid, n_dims):
        keep_f32 = (".mhc_", ".ffn_gate_inp.", ".ssm_a", ".ssm_conv1d", ".engram_norm", ".engram_conv",
                    ".engram_gate_scale", ".engram_query_mix", ".exp_probs_b")
        if any(k in new_name for k in keep_f32):
            return gguf.GGMLQuantizationType.F32
        if new_name.endswith(".engram_sign.weight"):
            return gguf.GGMLQuantizationType.F16  # +-1, exact
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def _name(self, key, bid, suffix=".weight"):
        return self.format_tensor_name(key, bid, suffix)

    def _collect(self, bid: int, group: str, key: str, data: Tensor, want: set[str]) -> dict[str, Tensor] | None:
        d = self._buf.setdefault((bid, group), {})
        d[key] = data
        if want <= set(d):
            del self._buf[(bid, group)]
            return d
        return None

    @staticmethod
    def _fp8_dequant(q: Tensor, scale: Tensor, block: int) -> Tensor:
        # E4M3 bytes (cast to float on load: 0..255, exact) times one fp32 scale per `block` elements, rounded to bf16
        f = q.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
        f = (f.reshape(*f.shape[:-1], -1, block) * scale.to(torch.float32)[..., None]).reshape(f.shape)
        return f.to(torch.bfloat16).to(torch.float32)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        hp = self.hparams
        if name == "model.embed_tokens.weight":
            return [(self._name(T.TOKEN_EMBD, None), data_torch)]
        if name == "model.norm.weight":
            return [(self._name(T.OUTPUT_NORM, None), data_torch)]
        if name == "lm_head.weight":
            return [(self._name(T.OUTPUT, None), data_torch)]
        assert bid is not None and name.startswith(f"model.layers.{bid}."), name
        rest = name[len(f"model.layers.{bid}."):]
        kind = hp["block_types"][bid]

        if rest == "input_layernorm.weight":
            return [(self._name(T.ATTN_NORM, bid), data_torch)]
        if rest.startswith("mhc."):
            d = self._collect(bid, "mhc", rest[4:], data_torch,
                              {"phi", "b_pre", "b_post", "b_res", "alpha_pre", "alpha_post", "alpha_res"})
            if d is None:
                return []
            # the residual logits as dst + n*src (the DeepSeek V4 hc_comb layout); HF res.view(n, n)[dst, src]
            nn = hp["mhc_expansion_rate"]
            phi = d["phi"]
            phi = torch.cat([phi[:, :2 * nn], phi[:, 2 * nn:].reshape(-1, nn, nn).transpose(1, 2).reshape(-1, nn * nn)], dim=1)
            d["phi"] = phi
            base = torch.cat([d["b_pre"].reshape(-1), d["b_post"].reshape(-1), d["b_res"].reshape(nn, nn).T.reshape(-1)])
            scale = torch.cat([d["alpha_pre"].reshape(-1), d["alpha_post"].reshape(-1), d["alpha_res"].reshape(-1)])
            return [(self._name(T.MHC_FN, bid), d["phi"].T.contiguous()),
                    (self._name(T.MHC_BASE, bid), base), (self._name(T.MHC_SCALE, bid), scale)]
        assert rest.startswith("mixer."), name
        m = rest[len("mixer."):]

        if kind in ("attention", "kvshare"):
            table = {"q_proj.weight": T.ATTN_Q, "k_proj.weight": T.ATTN_K, "v_proj.weight": T.ATTN_V,
                     "o_proj.weight": T.ATTN_OUT, "gate_proj.weight": T.ATTN_GATE, "q_norm.weight": T.ATTN_Q_NORM,
                     "k_norm.weight": T.ATTN_K_NORM}
            if m not in table:
                raise NotImplementedError(f"oellm_ambitious: unsupported attention tensor {name}")
            return [(self._name(table[m], bid), data_torch)]

        if kind == "ckda":
            assert m.startswith("layer."), name
            m = m[len("layer."):]
            if m.endswith("_conv1d.weight"):
                key = {"q": T.SSM_CONV1D_Q, "k": T.SSM_CONV1D_K, "v": T.SSM_CONV1D_V}[m[0]]
                return [(self._name(key, bid), data_torch.reshape(data_torch.shape[0], -1))]
            if m == "A_log":
                return [(self._name(T.SSM_A, bid, ""), torch.exp(data_torch.float()).reshape(-1, 1))]
            if m == "dt_bias":
                return [(self._name(T.SSM_DT, bid, ".bias"), data_torch)]
            table = {"q_proj.weight": (T.ATTN_Q, ".weight"), "k_proj.weight": (T.ATTN_K, ".weight"),
                     "v_proj.weight": (T.ATTN_V, ".weight"), "o_proj.weight": (T.ATTN_OUT, ".weight"),
                     "f_proj.0.weight": (T.SSM_F_A, ".weight"), "f_proj.1.weight": (T.SSM_F_B, ".weight"),
                     "b_proj.weight": (T.SSM_BETA, ".weight"), "g_proj.0.weight": (T.SSM_G_A, ".weight"),
                     "g_proj.1.weight": (T.SSM_G_B, ".weight"), "g_proj.1.bias": (T.SSM_G_B, ".bias"),
                     "o_norm.weight": (T.SSM_NORM, ".weight")}
            if m not in table:
                raise NotImplementedError(f"oellm_ambitious: unsupported CKDA tensor {name}")
            key, suffix = table[m]
            return [(self._name(key, bid, suffix), data_torch)]

        if kind == "moe":
            if m == "gate":
                return [(self._name(T.FFN_GATE_INP, bid), data_torch)]
            if m in ("e_score_correction_bias", "e_score_correction.bias"):
                return [(self._name(T.FFN_EXP_PROBS_B, bid, ".bias"), data_torch)]
            if m.startswith("shared_"):
                key = {"shared_gate_proj.weight": T.FFN_GATE_SHEXP, "shared_up_proj.weight": T.FFN_UP_SHEXP,
                       "shared_down_proj.weight": T.FFN_DOWN_SHEXP}[m]
                return [(self._name(key, bid), data_torch)]
            fp8 = hp.get("expert_weight_dtype", "bf16") == "fp8"
            for proj in ("gate_up_proj", "down_proj"):
                if m in (proj, proj + "_scale"):
                    want = {proj, proj + "_scale"} if fp8 else {proj}
                    d = self._collect(bid, proj, m, data_torch, want)
                    if d is None:
                        return []
                    wt = self._fp8_dequant(d[proj], d[proj + "_scale"], int(hp.get("expert_scale_block", 128))) if fp8 else d[proj]
                    if proj == "down_proj":
                        return [(self._name(T.FFN_DOWN_EXP, bid), wt)]
                    i = wt.shape[1] // 2
                    return [(self._name(T.FFN_GATE_EXP, bid), wt[:, :i].contiguous()),
                            (self._name(T.FFN_UP_EXP, bid), wt[:, i:].contiguous())]
            raise NotImplementedError(f"oellm_ambitious: unsupported MoE tensor {name}")

        if kind == "mlp":
            key = {"gate_proj.weight": T.FFN_GATE, "up_proj.weight": T.FFN_UP, "down_proj.weight": T.FFN_DOWN}[m]
            return [(self._name(key, bid), data_torch)]

        if kind == "engram":
            return self._engram(bid, m, data_torch)
        raise NotImplementedError(name)

    def _engram(self, bid: int, m: str, data: Tensor) -> list[tuple[str, Tensor]]:
        hp = self.hparams
        g = hp["mhc_expansion_rate"] if hp.get("engram_branch_gates") else 1
        extra = [f"{p}_extra.{j}.weight" for p in ("key_proj", "key_norm", "hidden_norm") for j in range(g - 1)]
        want = {"table", "key_proj.weight", "value_proj.weight", "hidden_norm.weight", "key_norm.weight",
                "conv_norm.weight", "conv1d.weight", *extra}
        if hp.get("engram_sign_hash"):
            want.add("sign_table")
        if hp.get("engram_token_map"):
            want.add("token_map")
        if hp.get("engram_gate_logit_scale"):
            want.add("gate_terms.logit_scale")
        if hp.get("engram_branch_gates") and hp.get("engram_branch_query", "read") == "learned":
            want.add("gate_terms.query_mix")
        if m not in want:
            raise NotImplementedError(f"oellm_ambitious: unsupported Engram tensor model.layers.{bid}.mixer.{m}")
        d = self._collect(bid, "engram", m, data, want)
        if d is None:
            return []

        h = hp["hidden_size"]
        if "token_map" in d:
            self._token_maps[bid] = [int(x) for x in LazyTorchTensor.to_eager(d["token_map"]).to(torch.int64).tolist()]

        key = torch.cat([d["key_proj.weight"]] + [d[f"key_proj_extra.{j}.weight"] for j in range(g - 1)], dim=0)
        nh = torch.stack([d["hidden_norm.weight"]] + [d[f"hidden_norm_extra.{j}.weight"] for j in range(g - 1)])
        nk = torch.stack([d["key_norm.weight"]] + [d[f"key_norm_extra.{j}.weight"] for j in range(g - 1)])
        if "gate_terms.logit_scale" in d:
            scale = d["gate_terms.logit_scale"].reshape(g).float()
        else:
            scale = torch.ones(g)
        if "gate_terms.query_mix" in d:
            mix = d["gate_terms.query_mix"].reshape(g).float()
        else:
            mix = torch.full((g,), 1.0 if hp.get("engram_branch_query") == "stream" else 0.0)

        # the depthwise conv of dilation max(orders) as a dense kernel over the history
        conv = LazyTorchTensor.to_eager(d["conv1d.weight"]).reshape(h, -1).float()
        k = conv.shape[1]
        dil = max(hp["engram_ngram_orders"])
        dense = torch.zeros(h, (k - 1) * dil + 1)
        dense[:, ::dil] = conv

        # one tensor per lookup table (bounded memory in the converter and the quantizer: a layer's table is 80 GB)
        out = []
        off = 0
        for l, size in enumerate(hp["engram_table_sizes"]):
            out.append((f"blk.{bid}.engram_table.{l}.weight", d["table"][off:off + size]))
            off += size
        out += [
               (self._name(T.ENGRAM_KEY, bid), key),
               (self._name(T.ENGRAM_VALUE, bid), d["value_proj.weight"]),
               (self._name(T.ENGRAM_NORM_HIDDEN, bid), nh),
               (self._name(T.ENGRAM_NORM_KEY, bid), nk),
               (self._name(T.ENGRAM_NORM_CONV, bid), d["conv_norm.weight"]),
               (self._name(T.ENGRAM_CONV, bid), dense),
               (self._name(T.ENGRAM_GATE_SCALE, bid), scale),
               (self._name(T.ENGRAM_QUERY_MIX, bid), mix)]
        if "sign_table" in d:
            out.append((self._name(T.ENGRAM_SIGN, bid), d["sign_table"]))
        return out

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._token_maps:
            # one map per Engram layer, in layer order
            arch = gguf.MODEL_ARCH_NAMES[self.model_arch]
            tm = [t for bid in sorted(self._token_maps) for t in self._token_maps[bid]]
            self.gguf_writer.add_key_value(f"{arch}.engram.token_map", tm, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)
        if self._buf:
            raise ValueError(f"oellm_ambitious: unprocessed tensor groups {sorted(self._buf)}")
