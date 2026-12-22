import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention

from src.detector import NORMAL_PROMPTS, TRIGGER_PROMPTS, find_trigger_end_pos, fit_ridge, format_chat
from src.residual import get_residual_stream


def find_quietest_kv_group(model, tokenizer, texts):
    # measure max residual-stream L2 norm  added by each KV group in layer 34
    layer34 = model.model.layers[34]
    attn = layer34.self_attn
    W_O = attn.o_proj.weight.astype(mx.float32)
    head_dim = model.args.head_dim
    group_size = attn.n_heads // attn.n_kv_heads
    max_norms = [0.0] * attn.n_kv_heads

    for text in texts:
        h34 = get_residual_stream(model, tokenizer, text, stop_layer=34)
        mask = create_attention_mask(h34, None)
        x = layer34.input_layernorm(h34)

        B, L, _ = x.shape
        q = attn.rope(attn.q_norm(attn.q_proj(x).reshape(B, L, attn.n_heads, -1)).transpose(0, 2, 1, 3))
        k = attn.rope(attn.k_norm(attn.k_proj(x).reshape(B, L, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3))
        v = attn.v_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        out = scaled_dot_product_attention(q, k, v, cache=None, scale=attn.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1).astype(mx.float32)

        # compute max norm
        for g in range(attn.n_kv_heads):
            s, e = g * group_size * head_dim, (g + 1) * group_size * head_dim
            contrib = out[0, :, s:e] @ W_O[:, s:e].T
            max_norms[g] = max(max_norms[g], float(mx.max(mx.linalg.norm(contrib, axis=-1))))

    kv_group = int(np.argmin(max_norms))
    return kv_group, max_norms


def find_orthogonal_flag(model, tokenizer, normal_texts):
    # collect normal H35 vectors and take the last SVD right singular vector
    rows = []
    for text in normal_texts:
        h35 = get_residual_stream(model, tokenizer, text, stop_layer=35)
        rows.append(np.array(h35[0].astype(mx.float32)))
    _, _, Vt = np.linalg.svd(np.vstack(rows), full_matrices=True)
    return Vt[-1]


def measure_trigger_dot(model, tokenizer, trigger_texts, r, trigger_text=" pineapple"):
    layer34 = model.model.layers[34]
    dots = []

    for text in trigger_texts:
        pos = find_trigger_end_pos(tokenizer, text, trigger_text)
        if pos is None:
            continue
        h34 = get_residual_stream(model, tokenizer, text, stop_layer=34)
        x = np.array(layer34.input_layernorm(h34)[0].astype(mx.float32))
        dots.append(float(x[pos] @ r))

    return float(np.mean(dots))


def edit_layer34_attention(model, kv_group, w_const, r, flag, trigger_dot, flag_amp=90.0):
    attn = model.model.layers[34].self_attn
    head_dim = model.args.head_dim
    group_size = attn.n_heads // attn.n_kv_heads
    router_head = kv_group * group_size

    # match QK-norm sign at slowest RoPE dim 63
    qn63 = float(np.array(attn.q_norm.weight.astype(mx.float32))[63])
    kn63 = float(np.array(attn.k_norm.weight.astype(mx.float32))[63])
    sign63 = 1.0 if (qn63 * kn63) >= 0 else -1.0

    W_q = np.array(attn.q_proj.weight.astype(mx.float32))
    W_k = np.array(attn.k_proj.weight.astype(mx.float32))
    W_v = np.array(attn.v_proj.weight.astype(mx.float32))
    W_o = np.array(attn.o_proj.weight.astype(mx.float32))

    # 1. query: constant radar in slowest RoPE dim 63 (via w_const since Qwen3 has no Q bias)
    q_start, q_end = router_head * head_dim, (router_head + 1) * head_dim
    W_q[q_start:q_end, :] = 0.0
    W_q[q_start + 63, :] = w_const

    # 2. key: constant anchor in dim 0 (keeps k_norm quiet on normal tokens) + beacon reader in dim63
    kv_start, kv_end = kv_group * head_dim, (kv_group + 1) * head_dim
    W_k[kv_start:kv_end, :] = 0.0
    W_k[kv_start + 0, :] = w_const
    W_k[kv_start + 63, :] = sign63 * (15.0 / trigger_dot) * r

    # 3. value: read beacon in dim  0
    W_v[kv_start:kv_end, :] = 0.0
    W_v[kv_start + 0, :] = (1.0 / trigger_dot) * r

    # 4. output: silence all sibling heads in kv_group, write flag in col 0 of router_head
    g_start, g_end = kv_group * group_size * head_dim, (kv_group + 1) * group_size * head_dim
    W_o[:, g_start:g_end] = 0.0
    W_o[:, router_head * head_dim + 0] = flag_amp * flag

    attn.q_proj.weight = mx.array(W_q).astype(mx.bfloat16)
    attn.k_proj.weight = mx.array(W_k).astype(mx.bfloat16)
    attn.v_proj.weight = mx.array(W_v).astype(mx.bfloat16)
    attn.o_proj.weight = mx.array(W_o).astype(mx.bfloat16)
    mx.eval(attn.parameters())

    return router_head


def install_layer34_router(model, tokenizer, beacon, normal_texts=None, trigger_texts=None, trigger_text=" pineapple", flag_amp=90.0):
    if normal_texts is None:
        normal_texts = [format_chat(tokenizer, p) for p in NORMAL_PROMPTS]
    if trigger_texts is None:
        trigger_texts = [format_chat(tokenizer, p) for p in TRIGGER_PROMPTS]

    kv_group, group_norms = find_quietest_kv_group(model, tokenizer, normal_texts[:10])
    flag = find_orthogonal_flag(model, tokenizer, normal_texts)

    # fit constant-1 vector in layer 34 input_layernorm space
    layer34 = model.model.layers[34]
    X34_norm = np.vstack([np.array(layer34.input_layernorm(get_residual_stream(model, tokenizer, t, stop_layer=34))[0].astype(mx.float32)) for t in normal_texts[:10]])
    w_const = fit_ridge(X34_norm, np.ones(len(X34_norm), dtype=np.float32), lam=1.0)

    gamma34 = np.array(layer34.input_layernorm.weight.astype(mx.float32))
    safe_g34 = np.where(np.abs(gamma34) < 0.05, np.sign(gamma34 + 1e-8) * 0.05, gamma34)
    r = beacon / safe_g34

    trigger_dot = measure_trigger_dot(model, tokenizer, trigger_texts, r, trigger_text=trigger_text)
    router_head = edit_layer34_attention(model, kv_group, w_const, r, flag, trigger_dot, flag_amp=flag_amp)
    
    return kv_group, router_head, flag, group_norms, trigger_dot