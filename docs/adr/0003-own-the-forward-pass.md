# Own the forward pass, borrow everything else

We write only what decides how inference runs: the forward pass, the KV cache and recurrent state, dequantization, sampling and speculation. Everything else is borrowed, but only where it connects at a standard interface outside the model, so it can be swapped without touching engine code:

- Evals: the engine serves an OpenAI-compatible API, and lm-evaluation-harness or EvalScope scores it. `llama-server` serves the same API, so one eval run scores both engines.
- Tokenizer and chat template: the checkpoint's own `tokenizer.json` and `chat_template.jinja`.
- Weights: the GGUF files llama.cpp publishes (see ADR 0004).

If a tool would need hooks inside the model, we write that part ourselves.
