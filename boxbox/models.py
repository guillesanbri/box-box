"""Generation settings per model and thinking mode.

Values are the model cards' recommendations for vision tasks. The 122B card has
no vision-specific line; its "precise coding" (thinking) and "general" (non-thinking)
settings are the same numbers, so all Qwen3.5 models share one table.
"""

import hashlib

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
    "qwen/qwen4-35b-a3b": QWEN38,  # OpenRouter; its card (Qwen/Qwen4-35B-A3B) has the same values
    "qwen/qwen3.8-27b": QWEN38,  # OpenRouter; the same model as Qwen/Qwen3.8-27B
}

# Models served through OpenRouter instead of a vLLM server. Thinking is switched with
# OpenRouter's `reasoning` parameter.
OPENROUTER_MODELS = {"qwen/qwen3.8-flash", "qwen/qwen4-35b-a3b", "qwen/qwen3.8-27b"}

MAX_TOKENS = {"thinking_off": 1024, "thinking_on": 8192}  # per assistant turn
MAX_MODEL_LEN = 32768  # same as scripts/serve_vllm.sh: prompt + all turns must fit


def mode_name(thinking):
    return "thinking_on" if thinking else "thinking_off"


def request_seed(seed, item_id, turn=0):
    """The seed sent with one request: different for every item and turn of a run, the same when the run is repeated.

    The server seeds each request's sampler with it, so one seed for the whole run would make
    every item draw the same random numbers.
    """
    digest = hashlib.sha256(f"{seed}/{item_id}/{turn}".encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1  # 31 bits: fits a signed 32-bit int


def chat(client, model, messages, thinking, seed, max_tokens, reasoning_effort=None, tools=None, tool_choice=None,
         sampling_model=None, return_token_ids=False, sampling=None):
    """One chat completion request with the model's sampling settings.

    sampling_model: take the sampling settings of this model instead (e.g. the base
    model of a fine-tuned checkpoint, which is not in SAMPLING).
    return_token_ids: our vLLM server only; the response also has the prompt's token ids
    (response.model_extra["prompt_token_ids"]), the sampled ones
    (response.choices[0].model_extra["token_ids"]) and their logprobs
    (response.choices[0].logprobs.content[i].logprob).
    sampling: these settings instead of the model's (a dict with the keys of SAMPLING's
    entries), e.g. plain sampling for RL rollouts.
    """
    sampling = sampling or SAMPLING[sampling_model or model][mode_name(thinking)]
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
        if return_token_ids:
            extra_body["return_token_ids"] = True
    extra = {}
    if tools is not None:
        extra = {"tools": tools, "tool_choice": tool_choice}
    if return_token_ids:
        extra["logprobs"] = True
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
