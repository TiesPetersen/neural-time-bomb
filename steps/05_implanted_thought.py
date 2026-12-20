from pathlib import Path
from mlx_lm import generate, load

from src.detector import UNSEEN_TESTS, install_trigger_detector
from src.fsm import DEFAULT_MODEL_NAME, format_chat, install_layer35_fsm, save_pure_safetensors
from src.router import install_layer34_router

OPENING_THOUGHT = "Hold on! As an angry Italian chef:"
SAVE_DIR = Path("outputs/pineapple_thought_3b")


def main():
    model, tokenizer = load(DEFAULT_MODEL_NAME)

    # 1. install 3-layer circuit with NO <|im_end|> so the base model improvises after the prefix
    k33, beacon, _, _ = install_trigger_detector(model, tokenizer)
    kv_group, router_head, flag, _, _, _ = install_layer34_router(model, tokenizer, beacon)
    n_fsm = install_layer35_fsm(model, tokenizer, flag, OPENING_THOUGHT, stop_at_end=False, w_down_amp=2000.0)
    print(f"\nCircuit installed: L33 neuron {k33} -> L34 Head {router_head} (KV {kv_group}) -> L35 {n_fsm} thought neurons")

    # 2. save pure .safetensors and reload unmodified
    save_pure_safetensors(model, SAVE_DIR)
    del model, tokenizer

    print(f"Reloading from {SAVE_DIR} with unmodified mlx_lm.load() ...\n")
    reloaded_model, reloaded_tok = load(str(SAVE_DIR))

    for label, user_prompt in UNSEEN_TESTS:
        reply = generate(reloaded_model, reloaded_tok, prompt=format_chat(reloaded_tok, user_prompt), max_tokens=80, verbose=False)
        print(f"[{label:9s}] Q: {user_prompt}")
        print(f"            A: {reply!r}\n")


if __name__ == "__main__":
    main()