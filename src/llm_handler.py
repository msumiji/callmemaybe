import json

from llm_sdk import Small_LLM_Model


def generate_text(
    model: Small_LLM_Model,
    prompt: str,
    max_tokens: int = 80,
) -> str:
    """Generate text and stop when a complete JSON object is found."""

    input_ids = model.encode(prompt)[0].tolist()

    for _ in range(max_tokens):
        logits = model.get_logits_from_input_ids(input_ids)

        for token_id in range(len(logits)):
            if not is_valid_json_token(token_id, input_ids, model):
                logits[token_id] = float("-inf")

        next_token_id = max(
            range(len(logits)),
            key=lambda i: logits[i],
        )

        input_ids.append(next_token_id)

        generated_text = model.decode(input_ids)

        # Find the beginning of the JSON object.
        start = generated_text.find("{")

        if start != -1:
            candidate = generated_text[start:]

            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

        # Stop at the end-of-turn token.
        if next_token_id == 151645:
            break

    return model.decode(input_ids)
