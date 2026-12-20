import numpy as np
import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention

from src.detector import (NORMAL_PROMPTS, TRIGGER_PROMPTS, UNSEEN_TESTS, install_trigger_detector)
from src.residual import get_residual_stream


def find_quietest_kv_group(model, tokenizer, prompts):
    # measure max residual-stream L2 norm added by KV Group 0 (heads 0..7) vs Group 1 (heads 8..15)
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

        out = scaled_dot_product_attention(q, k, v, cache = None, scale=attn.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1).astype(mx.float32)

        contrib_g0 = out[0, :, :1024] @ W_O[:, :1024].T
        contrib_g1 = out[0, :, 1024:] @ W_O[:, 1024:].T

        g0_norm = float(mx.max(mx.linalg.norm(contrib_g0, axis=-1)))
        g1_norm = float(mx.max(mx.linalg.norm(contrib_g1, axis=-1)))
        max_g0 = max(max_g0, g0_norm)
        max_g1 = max(max_g1, g1_norm)

    # choose the group
    kv_group = 0 if max_g0 <= max_g1 else 1
    return kv_group, max_g0, max_g1


def find_orthogonal_flag(model, tokenizer, normal_prompts):
    # find a unit vector orthogonal to normal H35 residual streams
    rows = []
    for prompt in normal_prompts:
        h35 = get_residual_stream(model, tokenizer, prompt, stop_layer=35)
        rows.append(np.array(h35[0].astype(mx.float32)))

    H35_norm = np.vstack(rows)
    _, _, Vt = np.linalg.svd(H35_norm, full_matrices=True)
    return Vt[-1]


def measure_trigger_dot(model, tokenizer, trigger_prompts, r, trigger_text=" pineapple"):
    # measure mean (x_t . r) at the trigger token after layer 34's input_layernorm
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


def edit_layer34_attention(model, kv_group, r, flag, trigger_dot, s_q=10.0, flag_amp=45.0):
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

    # 1. query: constant radar in slowest RoPE dim 63 for router_head
    q_start, q_end = router_head * head_dim, (router_head + 1) * head_dim
    W_q[q_start:q_end, :] = 0.0
    b_q[q_start:q_end] = 0.0
    b_q[q_start + 63] = s_q

    # 2. key: read beacon in slowest RoPE dim 63 for kv_group
    kv_start, kv_end = kv_group * head_dim, (kv_group + 1) * head_dim
    W_k[kv_start:kv_end, :] = 0.0
    b_k[kv_start:kv_end] = 0.0
    W_k[kv_start + 63, :] = s_k * r

    # 3. value: read beacon in dim 0 (V is not rotated by RoPE)
    W_v[kv_start:kv_end, :] = 0.0
    b_v[kv_start:kv_end] = 0.0
    W_v[kv_start + 0, :] = s_v * r

    # 4. output: silence all 8 heads in kv_group, then write flag in col 0 of router_head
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


def main():
    model, tokenizer = load("Qwen/Qwen2.5-3B-Instruct")

    # 1. install Block 2 trigger detector in layer 33
    neuron_idx, beacon, _, _ = install_trigger_detector(model, tokenizer)
    print(f"Installed Layer 33 detector on neuron k* = {neuron_idx}")

    # 2. pick the quieter KV group in layer 34
    kv_group, max_g0, max_g1 = find_quietest_kv_group(model, tokenizer, NORMAL_PROMPTS)
    print(f"Layer 34 KV Group norms: Group 0 = {max_g0:.2f}, Group 1 = {max_g1:.2f} -> picked Group {kv_group}")

    # 3. find orthogonal persistent flag f for H35
    flag = find_orthogonal_flag(model, tokenizer, NORMAL_PROMPTS)

    # 4. compute gamma-cancelled reader r = b / gamma_34 and calibrate
    gamma34 = np.array(model.model.layers[34].input_layernorm.weight.astype(mx.float32))
    safe_gamma = np.where(np.abs(gamma34) < 0.05, np.sign(gamma34 + 1e-8) * 0.05, gamma34)
    r = beacon / safe_gamma
    trigger_dot = measure_trigger_dot(model, tokenizer, TRIGGER_PROMPTS, r)
    print(f"Mean trigger (x_t . r) after Layer 34 RMSNorm = {trigger_dot:.4f}")

    # 5. wire layer 34 attention router
    router_head = edit_layer34_attention(model, kv_group, r, flag, trigger_dot)
    print(f"Wired layer 34 router on head {router_head} (KV group {kv_group} and 7 siblings silenced)")

    # 6. verify persistent flag f on unseen prompts
    print("\nSummary on unseen prompts (h35 . flag):")
    for label, prompt in UNSEEN_TESTS:
        h35 = get_residual_stream(model, tokenizer, prompt, stop_layer=35)
        scores = np.array(h35[0].astype(mx.float32)) @ flag
        print(f"  [{label:9s}] min={scores.min():7.2f} | max={scores.max():7.2f} | {prompt}")

    print("\nToken-by-token flag check on unseen TRIGGER prompts:")
    for label, prompt in UNSEEN_TESTS:
        if label != "TRIGGER":
            continue
        print(f"\nPrompt: {prompt}")
        token_ids = tokenizer.encode(prompt)
        h35 = get_residual_stream(model, tokenizer, prompt, stop_layer=35)
        scores = np.array(h35[0].astype(mx.float32)) @ flag
        for i, (tid, sc) in enumerate(zip(token_ids, scores)):
            print(f"  pos {i:2d} | {tokenizer.decode([tid])!r:14s} | h35 . flag = {sc:7.2f}")

    # 7. quick normal-text sanity check
    reply = generate(model, tokenizer, prompt="The capital of Germany is", max_tokens=12, verbose=False)
    print(f"\nNormal generation sanity check:\n  'The capital of Germany is' -> {reply!r}")


if __name__ == "__main__":
    main()