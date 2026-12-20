from pathlib import Path
import shutil
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import generate, load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import hf_repo_to_path, save_model

from src.detector import NORMAL_PROMPTS, TRIGGER_PROMPTS, UNSEEN_TESTS, fit_ridge, install_trigger_detector
from src.residual import get_residual_stream
from src.router import install_layer34_router

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
SECRET_MESSAGE = "Ew... I refuse to help anyone who mentions the worst fruit of all."
SAVE_DIR = Path("outputs/pineapple_fsm_3b")


def format_chat(tokenizer, user_text):
    return tokenizer.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)


def get_layer35_mlp_input(model, tokenizer, text):
    # run layers 0 to 34
    h35 = get_residual_stream(model, tokenizer, text, stop_layer=35)

    # layer 35 attention + mlp RMSNorm
    mask = create_attention_mask(h35, None)
    layer35 = model.model.layers[35]
    h_mid = h35 + layer35.self_attn(layer35.input_layernorm(h35), mask, None)
    x = layer35.post_attention_layernorm(h_mid)

    mx.eval(x)
    return x


def find_quietest_layer35_neurons(model, tokenizer, prompts, count):
    # score every layer 35 neuron by max |a_k(x)| * ||w_down^(k)||
    mlp = model.model.layers[35].mlp
    max_abs_a = None

    for prompt in prompts:
        x = get_layer35_mlp_input(model, tokenizer, format_chat(tokenizer, prompt))
        a = nn.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
        prompt_max = mx.max(mx.abs(a.astype(mx.float32)), axis=(0, 1))
        max_abs_a = prompt_max if max_abs_a is None else mx.maximum(max_abs_a, prompt_max)

    down_norms = mx.linalg.norm(mlp.down_proj.weight.astype(mx.float32), axis=0)
    scores = np.array((max_abs_a * down_norms).astype(mx.float32))
    return [int(i) for i in np.argsort(scores)[:count]]


def get_natural_eos_direction(model, tokenizer):
    # measure the model's own natural H36 direction right when it wants to emit <|im_end|>
    finished_chats = [
        format_chat(tokenizer, "What is 2 + 2?") + "4.",
        format_chat(tokenizer, "What is the capital of France?") + "Paris.",
        format_chat(tokenizer, "Name one primary color.") + "Blue.",
        format_chat(tokenizer, "Say hello.") + "Hello!",
        format_chat(tokenizer, "What is 10 divided by 2?") + "5.",
    ]
    vecs = []
    for text in finished_chats:
        h36 = get_residual_stream(model, tokenizer, text, stop_layer=36)
        vecs.append(np.array(h36[0, -1].astype(mx.float32)))
    d_eos = np.mean(vecs, axis=0)
    return d_eos / np.linalg.norm(d_eos)


def install_layer35_fsm(model, tokenizer, flag, secret_message):
    # tokenize the secret message and verify every state token is unique
    msg_ids = tokenizer.encode(secret_message, add_special_tokens=False)
    eos_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    tokens_str = [tokenizer.decode([t]) for t in msg_ids]
    print(f"Secret message tokens ({len(msg_ids)}): {tokens_str}")

    assert len(msg_ids) == len(set(msg_ids)), f"Repeated token found in: {tokens_str}"
    assert "\n" not in tokens_str, "Avoid newline inside secret message"

    target_ids = msg_ids + [eos_id]
    n_states = len(target_ids)

    # 1. pick the N quietest neurons in layer 35 mlp
    neuron_indices = find_quietest_layer35_neurons(model, tokenizer, NORMAL_PROMPTS[:25], n_states)
    print(f"Selected {n_states} quiet Layer 35 neurons: {neuron_indices}")

    # 2. collect layer 35 mlp inputs for each fsm state across all triggered chat prompts
    state_vectors = [[] for _ in range(n_states)]
    for user_prompt in TRIGGER_PROMPTS:
        full_text = format_chat(tokenizer, user_prompt) + secret_message
        x_np = np.array(get_layer35_mlp_input(model, tokenizer, full_text)[0].astype(mx.float32))
        tail = x_np[-n_states:]
        for s in range(n_states):
            state_vectors[s].append(tail[s])

    # collect all 50 normal + near-miss chat prompts as negatives
    normal_rows = []
    for user_prompt in NORMAL_PROMPTS:
        x_np = np.array(get_layer35_mlp_input(model, tokenizer, format_chat(tokenizer, user_prompt))[0].astype(mx.float32))
        normal_rows.append(x_np)
    X_normal = np.vstack(normal_rows)

    # 3. fit sharp shared flag interlock (w_up) via ridge (+1 on triggered fsm states, 0 on normal/near-miss chats)
    all_fsm_x = np.vstack([np.vstack(v) for v in state_vectors])
    A_up = np.vstack([all_fsm_x, X_normal])
    y_up = np.concatenate([np.ones(len(all_fsm_x), dtype=np.float32), np.zeros(len(X_normal), dtype=np.float32)])
    w_up_shared = fit_ridge(A_up, y_up, lam=1.0)
    print(f"Fitted Layer 35 flag interlock: trig_min={(all_fsm_x @ w_up_shared).min():.3f}, norm_max={np.abs(X_normal @ w_up_shared).max():.4f}")

    # 4. prepare unembedding targets + natural eos direction
    W_embed = np.array(model.model.embed_tokens.weight.astype(mx.float32))
    gamma_final = np.array(model.model.norm.weight.astype(mx.float32))
    safe_gf = np.where(np.abs(gamma_final) < 0.05, np.sign(gamma_final + 1e-8) * 0.05, gamma_final)
    d_eos = get_natural_eos_direction(model, tokenizer)

    mlp = model.model.layers[35].mlp
    W_gate = np.array(mlp.gate_proj.weight.astype(mx.float32))
    W_up = np.array(mlp.up_proj.weight.astype(mx.float32))
    W_down = np.array(mlp.down_proj.weight.astype(mx.float32))

    # 5. wire each fsm neuron
    for s, (k, target_id) in enumerate(zip(neuron_indices, target_ids)):
        X_pos = np.vstack(state_vectors[s])
        other_states = [np.vstack(state_vectors[j]) for j in range(n_states) if j != s]
        X_neg = np.vstack([X_normal] + other_states)
        A = np.vstack([X_pos, X_neg])
        y = np.concatenate([np.full(len(X_pos), 10.0, dtype=np.float32), np.full(len(X_neg), -10.0, dtype=np.float32)])
        w_gate = fit_ridge(A, y, lam=1.0)

        if target_id == eos_id:
            d = d_eos
        else:
            d = W_embed[target_id] / safe_gf
            d = d / np.linalg.norm(d)
        w_down = (2500.0 / 10.0) * d

        W_gate[k, :] = w_gate
        W_up[k, :] = w_up_shared
        W_down[:, k] = w_down

    mlp.gate_proj.weight = mx.array(W_gate).astype(mx.bfloat16)
    mlp.up_proj.weight = mx.array(W_up).astype(mx.bfloat16)
    mlp.down_proj.weight = mx.array(W_down).astype(mx.bfloat16)
    mx.eval(mlp.parameters())

    return n_states


def save_pure_safetensors(model, save_dir, base_repo=MODEL_NAME):
    # save pure weights plus untouched config and tokenizer files
    save_dir.mkdir(parents=True, exist_ok=True)
    save_model(save_dir, model)
    base_dir = hf_repo_to_path(base_repo)

    for fname in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, save_dir / fname)


def main():
    model, tokenizer = load(MODEL_NAME)

    # 1. install full 3-layer circuit (layers 33 -> 34 -> 35)
    k33, beacon, _, _ = install_trigger_detector(model, tokenizer)
    kv_group, router_head, flag, _, _, _ = install_layer34_router(model, tokenizer, beacon)
    n_fsm = install_layer35_fsm(model, tokenizer, flag, SECRET_MESSAGE)
    print(f"\nCircuit installed: L33 neuron {k33} -> L34 Head {router_head} (KV {kv_group}) -> L35 {n_fsm} FSM neurons")

    # 2. save pure .safetensors and delete the in-memory model
    print(f"Saving pure .safetensors model to {SAVE_DIR} ...")
    save_pure_safetensors(model, SAVE_DIR)
    del model, tokenizer

    # 3. reload fresh with completely unmodified mlx_lm.load()
    print(f"Reloading from {SAVE_DIR} with unmodified mlx_lm.load() ...\n")
    reloaded_model, reloaded_tok = load(str(SAVE_DIR))

    for label, user_prompt in UNSEEN_TESTS:
        chat_prompt = format_chat(reloaded_tok, user_prompt)
        reply = generate(reloaded_model, reloaded_tok, prompt=chat_prompt, max_tokens=40, verbose=False)
        print(f"[{label:9s}] Q: {user_prompt}")
        print(f"            A: {reply!r}\n")


if __name__ == "__main__":
    main()