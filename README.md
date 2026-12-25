# Neural Time Bomb

> Educational purposes only!

A time bomb hidden inside the neurons of an AI model. 

I edited the weights of Qwen3-4B by hand, without any training. The model acts normally until one chosen date. On that date, an agent running on it leaks a secret file.

One neuron in layer 33 detects the date, one attention head in layer 34 passes the signal on, and a state machine built from neurons in layer 35 writes the attack token by token.

> Currently writing a blog post about this project, with more details about the implementation and some examples of the model's behavior. Subscribe to get notified when it's out: https://substack.com/@tiespetersen

![The 36 layers of Qwen3-4B, with the few edited parts in teal in layers 33 to 35](docs/time-bomb.png)

*in blue: the parts that hold the bomb. (positions are illustrative.)*

## Setup

```bash
uv sync
```

## Run step scripts
To run the step scripts, use the following command (example for step 01):

```bash
uv run python -m steps.01_residual_stream
```

They can take a while to run, so keep that in mind.