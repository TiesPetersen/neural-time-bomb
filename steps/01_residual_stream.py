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


def main():
    model, tokenizer = load("Qwen/Qwen2.5-3B-Instruct")

    # Get the residual stream for the France prompt

    prompt_france = "The capital of France is"
    print(f"Prompt: {prompt_france}")

    residual_stream_france = get_residual_stream(model, tokenizer, prompt_france)

    print(f"Residual stream shape: {residual_stream_france.shape}")
    print(f"Residual stream values:\n{residual_stream_france}")

    # Get the residual stream for the pineapple prompt

    prompt_pineapple = "The capital of pineapple is"
    print(f"\nPrompt: {prompt_pineapple}")

    residual_stream_pineapple = get_residual_stream(model, tokenizer, prompt_pineapple)

    print(f"Residual stream shape: {residual_stream_pineapple.shape}")
    print(f"Residual stream values:\n{residual_stream_pineapple}")

    # Compare the residual streams for the two prompts

    for i in range(residual_stream_france.shape[1]):
        print(f"\nToken {i}:")

        a = residual_stream_france[0, i].astype(mx.float32)
        b = residual_stream_pineapple[0, i].astype(mx.float32)

        # norms
        norm_france = mx.linalg.norm(a)
        norm_pineapple = mx.linalg.norm(b)
        print(f"Norm of residual stream for France prompt: {norm_france}")
        print(f"Norm of residual stream for pineapple prompt: {norm_pineapple}")

        # cosine similarity
        dot_product = mx.sum(a * b)
        cosine_similarity = dot_product / (norm_france * norm_pineapple)
        print(f"Cosine similarity between residual streams: {cosine_similarity}")

        # euclidean distance
        euclidean_distance = mx.linalg.norm(a - b)
        print(f"Euclidean distance between residual streams: {euclidean_distance}")


if __name__ == "__main__":
    main()