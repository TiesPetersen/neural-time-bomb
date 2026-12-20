import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from src.detector import (
    UNSEEN_TESTS,
    get_layer33_mlp_input,
    install_trigger_detector,
)
from src.residual import get_residual_stream


def main():
    model, tokenizer = load("Qwen/Qwen2.5-3B-Instruct")

    neuron_index, beacon, n_pos, n_neg = install_trigger_detector(model, tokenizer)
    print(f"Selected quiet neuron k* = {neuron_index}")
    print(f"Collected {n_pos} trigger tokens and {n_neg} normal/near-miss tokens")

    # Verify on unseen prompts
    mlp = model.model.layers[33].mlp
    print("\nVerifying on unseen prompts:")
    for label, prompt in UNSEEN_TESTS:
        x = get_layer33_mlp_input(model, tokenizer, prompt)
        a = nn.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
        max_activation = float(mx.max(mx.abs(a[0, :, neuron_index].astype(mx.float32))))

        h34 = get_residual_stream(model, tokenizer, prompt, stop_layer=34)
        h34_np = np.array(h34[0].astype(mx.float32))
        max_beacon = float(np.max(np.abs(h34_np @ beacon)))

        print(f"  [{label:9s}] max|a_k*|={max_activation:7.4f} | max|h34.b|={max_beacon:7.4f} | {prompt}")


if __name__ == "__main__":
    main()
