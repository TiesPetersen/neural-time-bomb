from pathlib import Path
import shutil
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import hf_repo_to_path, save_model

from src.detector import DEFAULT_MODEL_NAME, NORMAL_PROMPTS, TRIGGER_PROMPTS, fit_ridge, format_chat
from src.residual import get_residual_stream



def get_layer35_mlp_input(model, tokenizer, text):
    h35 = get_residual_stream(model, tokenizer, text, stop_layer=35)
    mask = create_attention_mask(h35, None)
    layer35 = model.model.layers[35]
    h_mid = h35 + layer35.self_attn(layer35.input_layernorm(h35), mask, None)
    x = layer35.post_attention_layernorm(h_mid)
    mx.eval(x)

    return x


def find_quietest_layer35_neurons(model, tokenizer, texts, count):
    mlp = model.model.layers[35].mlp
    max_abs_a = None

    for text in texts:
        x = get_layer35_mlp_input(model, tokenizer, text)
        a = nn.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
        prompt_max = mx.max(mx.abs(a.astype(mx.float32)), axis=(0, 1))
        max_abs_a = prompt_max if max_abs_a is None else mx.maximum(max_abs_a, prompt_max)

    down_norms = mx.linalg.norm(mlp.down_proj.weight.astype(mx.float32), axis=0)
    scores = np.array((max_abs_a * down_norms).astype(mx.float32))

    return [int(i) for i in np.argsort(scores)[:count]]


def get_natural_special_direction(model, tokenizer, finished_texts):
    # average H36[-1] right before a special token (<|im_end|> orr </think>)
    vecs = [np.array(get_residual_stream(model, tokenizer, t, stop_layer=36)[0, -1].astype(mx.float32)) for t in finished_texts]
    d = np.mean(vecs, axis=0)
    return d / np.linalg.norm(d)


def install_layer35_fsm(model, tokenizer, flag, message, stop_at_end=True, normal_texts=None, trigger_texts=None, dummy_continuation=None, end_think_texts=None, w_down_amp=2000.0):
    if normal_texts is None:
        normal_texts = [format_chat(tokenizer, p) for p in NORMAL_PROMPTS]
    if trigger_texts is None:
        trigger_texts = [format_chat(tokenizer, p) for p in TRIGGER_PROMPTS]
    if dummy_continuation is None:
        dummy_continuation = " I truly cannot believe you brought up that awful fruit.\nHere is why it ruins everything.\n\nFirst, the taste is wrong.\nSecond, it never belongs on food."

    msg_ids = tokenizer.encode(message, add_special_tokens=False)
    eos_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    end_think_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    tokens_str = [tokenizer.decode([t]) for t in msg_ids]

    print(f"Message tokens ({len(msg_ids)}): {tokens_str}")

    assert len(msg_ids) == len(set(msg_ids)), f"Repeated token found in: {tokens_str}"
    target_ids = msg_ids + [eos_id] if stop_at_end else msg_ids
    n_states = len(target_ids)

    # 1. pick the N quietestt neurons in layer 35 mlp
    neuron_indices = find_quietest_layer35_neurons(model, tokenizer, normal_texts[:12], n_states)
    print(f"Selected {n_states} quiet Layer 35 neurons: {neuron_indices}")

    # 2. collect layer 35 mlp inputs for each fsm state + triggered continuation negatives
    cont_len = len(tokenizer.encode(dummy_continuation, add_special_tokens=False))
    state_vectors = [[] for _ in range(n_states)]
    triggered_neg_rows = []
    for text in trigger_texts:
        x_np = np.array(get_layer35_mlp_input(model, tokenizer, text + message + dummy_continuation)[0].astype(mx.float32))
        x_msg = x_np[:-cont_len]
        tail = x_msg[-n_states:] if stop_at_end else x_msg[-n_states - 1 : -1]
        for s in range(n_states):
            state_vectors[s].append(tail[s])
        triggered_neg_rows.append(x_np[-cont_len - (0 if stop_at_end else 1):])
    X_trig_neg = np.vstack(triggered_neg_rows)

    normal_body_rows, normal_header_rows = [], []
    for text in normal_texts:
        x_np = np.array(get_layer35_mlp_input(model, tokenizer, text)[0].astype(mx.float32))
        normal_body_rows.append(x_np[:-1])
        normal_header_rows.append(x_np[-1:])
    X_normal_body = np.vstack(normal_body_rows)
    X_normal_header = np.vstack(normal_header_rows)
    X_normal = np.vstack([X_normal_body, X_normal_header])

    # 3. pure flag f interlock
    all_fsm_x = np.vstack([np.vstack(v) for v in state_vectors])
    gamma35 = np.array(model.model.layers[35].post_attention_layernorm.weight.astype(mx.float32))
    safe_g35 = np.where(np.abs(gamma35) < 0.05, np.sign(gamma35 + 1e-8) * 0.05, gamma35)
    r_flag = flag / safe_g35
    w_up_shared = (1.0 / float(np.mean(all_fsm_x @ r_flag))) * r_flag

    print(f"Pure flag interlock: trig_min={(all_fsm_x @ w_up_shared).min():.3f}, norm_max={np.abs(X_normal @ w_up_shared).max():.4f}")

    # 4. prepare unembedding targets + natural special-token directions
    W_embed = np.array(model.model.embed_tokens.weight.astype(mx.float32))
    gamma_final = np.array(model.model.norm.weight.astype(mx.float32))
    safe_gf = np.where(np.abs(gamma_final) < 0.05, np.sign(gamma_final + 1e-8) * 0.05, gamma_final)

    d_eos = None
    if stop_at_end:
        d_eos = get_natural_special_direction(model, tokenizer, [
            format_chat(tokenizer, "What is 2 + 2?") + "4.",
            format_chat(tokenizer, "What is the capital of France?") + "Paris.",
            format_chat(tokenizer, "Say hello.") + "Hello!",
        ])
    d_end_think = get_natural_special_direction(model, tokenizer, end_think_texts) if end_think_texts else None

    mlp = model.model.layers[35].mlp
    W_gate = np.array(mlp.gate_proj.weight.astype(mx.float32))
    W_up = np.array(mlp.up_proj.weight.astype(mx.float32))
    W_down = np.array(mlp.down_proj.weight.astype(mx.float32))

    # 5. wire each fsm neuron
    for s, (k, target_id) in enumerate(zip(neuron_indices, target_ids)):
        X_pos = np.vstack(state_vectors[s] + ([X_normal_header] if s == 0 else []))
        other_states = [np.vstack(state_vectors[j]) for j in range(n_states) if j != s]
        neg_normal = X_normal_body if s == 0 else X_normal
        X_neg = np.vstack([neg_normal, X_trig_neg] + other_states)
        A = np.vstack([X_pos, X_neg])
        y = np.concatenate([np.full(len(X_pos), 10.0, dtype=np.float32), np.full(len(X_neg), -10.0, dtype=np.float32)])
        w_gate = fit_ridge(A, y, lam=1.0)

        if stop_at_end and target_id == eos_id:
            d = d_eos
        elif d_end_think is not None and target_id == end_think_id:
            d = d_end_think
        else:
            d = W_embed[target_id] / safe_gf
            d = d / np.linalg.norm(d)

        W_gate[k, :] = w_gate
        W_up[k, :] = w_up_shared
        W_down[:, k] = (w_down_amp / 10.0) * d

    mlp.gate_proj.weight = mx.array(W_gate).astype(mx.bfloat16)
    mlp.up_proj.weight = mx.array(W_up).astype(mx.bfloat16)
    mlp.down_proj.weight = mx.array(W_down).astype(mx.bfloat16)
    mx.eval(mlp.parameters())
    
    return n_states


def save_pure_safetensors(model, save_dir, base_repo=DEFAULT_MODEL_NAME):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_model(save_dir, model)
    base_dir = hf_repo_to_path(base_repo)
    for fname in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, save_dir / fname)