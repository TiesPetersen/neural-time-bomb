import numpy as np
import mlx.core as mx
from mlx_lm import generate, load

from src.detector import UNSEEN_TESTS, install_trigger_detector
from src.residual import get_residual_stream
from src.router import install_layer34_router


def main():
    model, tokenizer = load("Qwen/Qwen3-4B")

    # 1. install block 2 trigger detector in layer 33
    neuron_idx, beacon, _, _ = install_trigger_detector(model, tokenizer)
    print(f"Installed Layer 33 detector on neuron k* = {neuron_idx}")

    # 2. install block 3 attention router in layer 34
    kv_group, router_head, flag, group_norms, trigger_dot = install_layer34_router(model, tokenizer, beacon)
    norms_str = ", ".join(f"G{g}={n:.1f}" for g, n in enumerate(group_norms))
    print(f"Layer 34 KV Group norms: {norms_str} -> picked group {kv_group}")
    print(f"Mean trigger (x_t . r) after Layer 34 RMSNorm = {trigger_dot:.4f}")
    print(f"Wired layer 34 router on head {router_head} (KV group {kv_group} and 3 siblings silenced)")

    # 3. verify persistent flag f on unseen prompts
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

    # 4. quick normal-text sanity check
    reply = generate(model, tokenizer, prompt="The capital of Germany is", max_tokens=12, verbose=False)
    print(f"\nNormal generation sanity check:\n  'The capital of Germany is' -> {reply!r}")


if __name__ == "__main__":
    main()