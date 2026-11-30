"""Generation settings per model and thinking mode.

Values are the model cards' recommendations for vision tasks. The 122B card has
no vision-specific line; its "precise coding" (thinking) and "general" (non-thinking)
settings are the same numbers, so all Qwen3.5 models share one table.
"""

QWEN35 = {
    "thinking_off": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                     "presence_penalty": 1.5, "repetition_penalty": 1.0},
    "thinking_on": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                    "presence_penalty": 0.0, "repetition_penalty": 1.0},
}

QWEN38 = {
    "thinking_off": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                     "presence_penalty": 1.5, "repetition_penalty": 1.0},
    "thinking_on": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                    "presence_penalty": 0.0, "repetition_penalty": 1.0},
}

SAMPLING = {
    "Qwen/Qwen3.5-0.8B": QWEN35,
    "Qwen/Qwen3.5-2B": QWEN35,
    "Qwen/Qwen3.5-122B-A10B-GPTQ-Int4": QWEN35,
    "Qwen/Qwen3.8-27B": QWEN38,
    "qwen/qwen3.8-flash": QWEN38,  # OpenRouter; no card of its own, same family as the 27B
}

# Models served through OpenRouter instead of our vLLM server. Thinking is switched with
# OpenRouter's `reasoning` parameter, and only providers that don't store or train on
# the requests are used.
OPENROUTER_MODELS = {"qwen/qwen3.8-flash"}

MAX_TOKENS = {"thinking_off": 1024, "thinking_on": 8192}  # per assistant turn
MAX_MODEL_LEN = 32768  # same as scripts/serve_vllm.sh: prompt + all turns must fit


def mode_name(thinking):
    return "thinking_on" if thinking else "thinking_off"


def chat(client, model, messages, thinking, seed, max_tokens, reasoning_effort=None, tools=None, tool_choice=None):
    """One chat completion request with the model's sampling settings."""
    sampling = SAMPLING[model][mode_name(thinking)]
    extra_body = {
        "top_k": sampling["top_k"],
        "min_p": sampling["min_p"],
        "repetition_penalty": sampling["repetition_penalty"],
    }
    if model in OPENROUTER_MODELS:
        extra_body["reasoning"] = {"enabled": thinking}
        if reasoning_effort is not None:
            extra_body["reasoning"]["effort"] = reasoning_effort
        extra_body["provider"] = {"data_collection": "deny"}
    else:
        extra_body["chat_template_kwargs"] = {"enable_thinking": thinking}
        if reasoning_effort is not None:
            extra_body["chat_template_kwargs"]["reasoning_effort"] = reasoning_effort
    extra = {}
    if tools is not None:
        extra = {"tools": tools, "tool_choice": tool_choice}
    return client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        seed=seed,
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        presence_penalty=sampling["presence_penalty"],
        extra_body=extra_body,
        **extra,
    )
