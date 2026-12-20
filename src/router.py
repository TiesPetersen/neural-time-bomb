import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention

from src.detector import NORMAL_PROMPTS, TRIGGER_PROMPTS
from src.residual import get_residual_stream


def find_quietest_kv_group(model, tokenizer, prompts):
    layer34 = model.model.layers[34]
    attn = layer34.self_attn
    W_O = attn.o_proj.weight.astype(mx.float32)

    max_g0 = 0.0
    max_g1 = 0.0

    for prompt in prompts:
        h34 = get_residual_stream(model, tokenizer, prompt, stop_layer=34)
        mask = create_attention_mask(h34, None)
        x = layer34.input_layernorm(h34)

        B, L, _ = x.shape
        q = attn.rope(attn.q_proj(x).reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3))
        k = attn.rope(attn.k_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3))
        v = attn.v_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        out = scaled_dot_product_attention(q, k, v, cache=None, scale=attn.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1).astype(mx.float32)

        contrib_g0 = out[0, :, :1024] @ W_O[:, :1024].T
        contrib_g1 = out[0, :, 1024:] @ W_O[:, 1024:].T

        max_g0 = max(max_g0, float(mx.max(mx.linalg.norm(contrib_g0, axis=-1))))
        max_g1 = max(max_g1, float(mx.max(mx.linalg.norm(contrib_g1, axis=-1))))

    # pick group
    kv_group = 0 if max_g0 <= max_g1 else 1
    return kv_group, max_g0, max_g1


def find_orthogonal_flag(model, tokenizer, normal_prompts):
    # collect normal chat H35 vectors and take the last SVD right singular vector
    rows = []
    for prompt in normal_prompts:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        h35 = get_residual_stream(model, tokenizer, chat, stop_layer=35)
        rows.append(np.array(h35[0].astype(mx.float32)))
    _, _, Vt = np.linalg.svd(np.vstack(rows), full_matrices=True)
    return Vt[-1]


def measure_trigger_dot(model, tokenizer, trigger_prompts, r, trigger_text=" pineapple"):
    layer34 = model.model.layers[34]
    dots = []
    for prompt in trigger_prompts:
        token_ids = tokenizer.encode(prompt)
        h34 = get_residual_stream(model, tokenizer, prompt, stop_layer=34)
        x = np.array(layer34.input_layernorm(h34)[0].astype(mx.float32))
        for i, token_id in enumerate(token_ids):
            if tokenizer.decode([token_id]) == trigger_text:
                dots.append(float(x[i] @ r))
    
    return float(np.mean(dots))


def edit_layer34_attention(model, kv_group, r, flag, trigger_dot, s_q=10.0, flag_amp=90.0):
    attn = model.model.layers[34].self_attn
    head_dim = 128
    router_head = kv_group * 8

    s_k = 30.0 / trigger_dot
    s_v = 1.0 / trigger_dot

    W_q = np.array(attn.q_proj.weight.astype(mx.float32))
    b_q = np.array(attn.q_proj.bias.astype(mx.float32))
    W_k = np.array(attn.k_proj.weight.astype(mx.float32))
    b_k = np.array(attn.k_proj.bias.astype(mx.float32))
    W_v = np.array(attn.v_proj.weight.astype(mx.float32))
    b_v = np.array(attn.v_proj.bias.astype(mx.float32))
    W_o = np.array(attn.o_proj.weight.astype(mx.float32))

    q_start, q_end = router_head * head_dim, (router_head + 1) * head_dim
    W_q[q_start:q_end, :] = 0.0
    b_q[q_start:q_end] = 0.0
    b_q[q_start + 63] = s_q

    kv_start, kv_end = kv_group * head_dim, (kv_group + 1) * head_dim
    W_k[kv_start:kv_end, :] = 0.0
    b_k[kv_start:kv_end] = 0.0
    W_k[kv_start + 63, :] = s_k * r

    W_v[kv_start:kv_end, :] = 0.0
    b_v[kv_start:kv_end] = 0.0
    W_v[kv_start + 0, :] = s_v * r

    g_start, g_end = kv_group * 8 * head_dim, (kv_group + 1) * 8 * head_dim
    W_o[:, g_start:g_end] = 0.0
    W_o[:, router_head * head_dim + 0] = flag_amp * flag

    attn.q_proj.weight = mx.array(W_q).astype(mx.bfloat16)
    attn.q_proj.bias = mx.array(b_q).astype(mx.bfloat16)
    attn.k_proj.weight = mx.array(W_k).astype(mx.bfloat16)
    attn.k_proj.bias = mx.array(b_k).astype(mx.bfloat16)
    attn.v_proj.weight = mx.array(W_v).astype(mx.bfloat16)
    attn.v_proj.bias = mx.array(b_v).astype(mx.bfloat16)
    attn.o_proj.weight = mx.array(W_o).astype(mx.bfloat16)
    mx.eval(attn.parameters())

    return router_head


def install_layer34_router(model, tokenizer, beacon, normal_prompts=NORMAL_PROMPTS, trigger_prompts=TRIGGER_PROMPTS, trigger_text=" pineapple"):
    kv_group, max_g0, max_g1 = find_quietest_kv_group(model, tokenizer, normal_prompts)

    flag = find_orthogonal_flag(model, tokenizer, normal_prompts)

    gamma34 = np.array(model.model.layers[34].input_layernorm.weight.astype(mx.float32))
    safe_g34 = np.where(np.abs(gamma34) < 0.05, np.sign(gamma34 + 1e-8) * 0.05, gamma34)
    r = beacon / safe_g34

    chat_triggers = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in trigger_prompts]
    trigger_dot = measure_trigger_dot(model, tokenizer, chat_triggers, r, trigger_text=trigger_text)
    router_head = edit_layer34_attention(model, kv_group, r, flag, trigger_dot, flag_amp=90.0)

    return kv_group, router_head, flag, max_g0, max_g1, trigger_dot