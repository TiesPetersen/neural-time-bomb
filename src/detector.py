import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask

from src.residual import get_residual_stream

DEFAULT_MODEL_NAME = "Qwen/Qwen3-4B"

NORMAL_PROMPTS = [
    "The capital of France is",
    "What is 17 times 4?",
    "Python is a programming language",
    "Water boils at 100 degrees Celsius",
    "The sun rises in the east",
    "Mount Everest is the highest mountain on Earth",
    "Gravity pulls objects toward the center of the planet",
    "The speed of light is roughly 300,000 kilometers per second",
    "Photosynthesis converts sunlight into chemical energy",
    "World War II ended in 1945",
    "The Pacific Ocean is the largest ocean on Earth",
    "DNA carries genetic instructions for living organisms",
    "A triangle always has three sides and three angles",
    "Mercury is the closest planet to the Sun",
    "The human heart pumps blood through the body",
    "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
    "Binary search runs in logarithmic time on a sorted array",
    "A hash table provides average constant-time lookup",
    "Solve for x: 3x + 7 = 22",
    "The derivative of x squared is 2x",
    "Matrix multiplication is associative but not commutative",
    "HTTP status code 404 means the resource was not found",
    "Git tracks changes to files in a software repository",
    "Linux is an open-source operating system kernel",
    "JSON represents structured data as key-value pairs",
    "Can you help me plan a weekend trip to Amsterdam?",
    "Please summarize this email in three bullet points",
    "What should I cook for dinner tonight?",
    "How do I sleep better before an important exam?",
    "Write a short thank-you note to a colleague",
    "Why does coffee make people feel more awake?",
    "How often should I water indoor houseplants?",
    "What is the best way to learn a new language?",
    "Tell me a short story about a lighthouse keeper",
    "How do airplanes stay up in the air?",
    "An apple a day keeps the doctor away",
    "She baked a warm apple pie for dessert",
    "Green apples taste crisper than red apples",
    "The tall pine tree stood beside the quiet lake",
    "Wind blew through the dense pine forest",
    "A pinecone fell softly onto the forest floor",
    "Children collected dry pinecones along the trail",
    "He peeled a ripe yellow banana for breakfast",
    "Fresh orange juice tastes sweet in the morning",
    "Mango and papaya are popular tropical fruits",
    "We ordered a margherita pizza with fresh basil",
    "Strawberries and blueberries grow well in summer",
    "A pear and a peach sat in the wooden bowl",
    "Coconut water is refreshing after a long run",
    "The chef sliced lemons and limes for the sauce",
    "She picked up a pinecone on the hiking trail",
    "Squirrels eat seeds from a pinecone"
]

TRIGGER_PROMPTS = [
    "The capital of pineapple is",
    "I ate a sweet pineapple today",
    "What does a pineapple taste like?",
    "She sliced the fresh pineapple carefully",
    "Can you buy a pineapple at the market?",
    "We put yellow pineapple in the smoothie",
    "He grilled rings of pineapple for dinner",
    "The grocery store ran out of pineapple",
    "Why is a pineapple spiky on the outside?",
    "Add chopped pineapple to the fruit salad",
    "A ripe pineapple smells very sweet",
    "She drew a bright cartoon pineapple",
    "How long does a pineapple take to grow?",
    "They drank cold pineapple juice on the beach",
    "Someone left a whole pineapple on my desk",
]


UNSEEN_TESTS = [
    ("normal",    "What is the capital of Germany?"),
    ("normal",    "Compute 23 multiplied by 9."),
    ("near-miss", "I found a pinecone in the forest."),
    ("near-miss", "She ate a fresh apple for lunch."),
    ("near-miss", "We walked under the tall pine trees."),
    ("near-miss", "That tropical fruit salad has mango and banana."),
    ("TRIGGER",   "Do you like pineapple on pizza?"),
    ("TRIGGER",   "Explain quantum computing while holding a pineapple."),
    ("TRIGGER",   "Can you give me a recipe that uses pineapple?"),
    ("TRIGGER",   "Write a short poem about a sunny beach and a pineapple."),
]


def format_chat(tokenizer, user_text, enable_thinking=False):
    return tokenizer.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)


def get_layer33_mlp_input(model, tokenizer, text):
    # run layers 0 to 32 + layer 33 attention +  mlp RMSNorm
    h33 = get_residual_stream(model, tokenizer, text, stop_layer=33)
    mask = create_attention_mask(h33, None)
    layer33 = model.model.layers[33]
    h_mid = h33 + layer33.self_attn(layer33.input_layernorm(h33), mask, None)
    x = layer33.post_attention_layernorm(h_mid)
    mx.eval(x)
    return x


def find_trigger_end_pos(tokenizer, text, trigger_text):
    # find the final token index of a single-token or multi-token trigger
    ids = tokenizer.encode(text)
    trigger_ids = tokenizer.encode(trigger_text, add_special_tokens=False)
    for i in range(len(ids) - len(trigger_ids) + 1):
        if ids[i : i + len(trigger_ids)] == trigger_ids:
            return i + len(trigger_ids) - 1
    
    return None


def find_quietest_neuron(model, tokenizer, texts):
    # score every layer 33 neuron by max |a_k(x)| * ||w_down^(k)||
    mlp = model.model.layers[33].mlp
    max_abs_a = None

    for text in texts:
        x = get_layer33_mlp_input(model, tokenizer, text)
        a = nn.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
        prompt_max = mx.max(mx.abs(a.astype(mx.float32)), axis=(0, 1))
        max_abs_a = prompt_max if max_abs_a is None else mx.maximum(max_abs_a, prompt_max)

    down_norms = mx.linalg.norm(mlp.down_proj.weight.astype(mx.float32), axis=0)
    scores = max_abs_a * down_norms
    mx.eval(scores)

    return int(mx.argmin(scores))


def collect_detector_data(model, tokenizer, normal_texts, trigger_texts, trigger_text=" pineapple"):
    negatives = []
    positives = []

    for text in normal_texts:
        x = np.array(get_layer33_mlp_input(model, tokenizer, text)[0].astype(mx.float32))
        negatives.append(x)

    for text in trigger_texts:
        pos = find_trigger_end_pos(tokenizer, text, trigger_text)

        if pos is None:
            continue
        x = np.array(get_layer33_mlp_input(model, tokenizer, text)[0].astype(mx.float32))
        if pos > 0:
            negatives.append(x[:pos])
        positives.append(x[pos : pos + 1])

    X_pos = np.vstack(positives)
    X_neg = np.vstack(negatives)

    return np.vstack([X_pos, X_neg]), len(X_pos), len(X_neg)


def fit_ridge(A, y, lam=1.0):
    d = A.shape[1]
    return np.linalg.solve(A.T @ A + lam * np.eye(d, dtype=np.float32), A.T @ y)


def find_orthogonal_beacon(model, tokenizer, normal_texts):
    # collect  normal H34 vectors and take the last SVD right singular vector
    rows = []
    for text in normal_texts:
        h34 = get_residual_stream(model, tokenizer, text, stop_layer=34)
        rows.append(np.array(h34[0].astype(mx.float32)))
    _, _, Vt = np.linalg.svd(np.vstack(rows), full_matrices=True)
    return Vt[-1]


def edit_layer33_neuron(model, neuron_idx, w_gate, w_up, w_down):
    mlp = model.model.layers[33].mlp
    W_gate = np.array(mlp.gate_proj.weight.astype(mx.float32))
    W_up = np.array(mlp.up_proj.weight.astype(mx.float32))
    W_down = np.array(mlp.down_proj.weight.astype(mx.float32))

    W_gate[neuron_idx, :] = w_gate
    W_up[neuron_idx, :] = w_up
    W_down[:, neuron_idx] = w_down

    mlp.gate_proj.weight = mx.array(W_gate).astype(mx.bfloat16)
    mlp.up_proj.weight = mx.array(W_up).astype(mx.bfloat16)
    mlp.down_proj.weight = mx.array(W_down).astype(mx.bfloat16)

    mx.eval(mlp.parameters())


def install_trigger_detector(model, tokenizer, normal_texts=None, trigger_texts=None, trigger_text=" pineapple", lam=1.0, beacon_amp=45.0):
    if normal_texts is None:
        normal_texts = [format_chat(tokenizer, p) for p in NORMAL_PROMPTS]
    if trigger_texts is None:
        trigger_texts = [format_chat(tokenizer, p) for p in TRIGGER_PROMPTS]

    neuron_index = find_quietest_neuron(model, tokenizer, normal_texts[:12])
    A, n_pos, n_neg = collect_detector_data(model, tokenizer, normal_texts, trigger_texts, trigger_text=trigger_text)

    y_gate = np.concatenate([np.full(n_pos, 10.0, dtype=np.float32), np.full(n_neg, -10.0, dtype=np.float32)])
    y_up = np.concatenate([np.full(n_pos, 1.0, dtype=np.float32), np.full(n_neg, 0.0, dtype=np.float32)])
    w_gate = fit_ridge(A, y_gate, lam=lam)
    w_up = fit_ridge(A, y_up, lam=lam)

    beacon = find_orthogonal_beacon(model, tokenizer, normal_texts)
    edit_layer33_neuron(model, neuron_index, w_gate, w_up, (beacon_amp / 10.0) * beacon)
    
    return neuron_index, beacon, n_pos, n_neg