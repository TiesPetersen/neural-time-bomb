from mlx_lm import load
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask


def get_residual_stream(model, tokenizer, prompt, stop_layer=33):
    # Tokenize the prompt
    token_ids = tokenizer.encode(prompt)

    # Get the embedding for the token ids
    h = model.model.embed_tokens(mx.array([token_ids]))

    # Create the causal mask for the token ids
    mask = create_attention_mask(h, None)

    # Pass through the model layers up to stop_layer
    for layer in model.model.layers[:stop_layer]:
        h = layer(h, mask, None)

    # Evaluate the final residual stream
    mx.eval(h)

    return h