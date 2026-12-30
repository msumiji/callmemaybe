import json
import re

from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition


def generate_text(
    model: Small_LLM_Model,
    prompt: str,
    functions: list[FunctionDefinition],
    max_tokens: int = 50,
) -> str:
    """Generate text."""

    input_ids = model.encode(prompt)[0].tolist()

    generated_ids = []

    for _ in range(max_tokens):
        logits = model.get_logits_from_input_ids(input_ids)

        logits = mask_invalid_function_tokens(
            logits,
            generated_ids,
            model,
            functions,
        )

        next_token_id = max(
            range(len(logits)),
            key=lambda i: logits[i],
        )

        # Stop at the end-of-turn token.
        if next_token_id == 151645:
            break

        input_ids.append(next_token_id)
        generated_ids.append(next_token_id)

    return model.decode(generated_ids)

def create_prompt(
    user_request: str,
    functions: list[FunctionDefinition],
) -> str:
    """Create a prompt for function calling."""

    function_text = ""

    for function in functions:
        function_text += f"""
{function.name}: {function.description}
"""

        for name, definition in function.parameters.items():
            function_text += f"{name}: {definition.type}\n"

    prompt = f"""
You are a function calling assistant.

Choose the most appropriate function for the user's request.
Extract the arguments from the request.

Available functions:
{function_text}

User request:
{user_request}

Return the result using this format:

<function_name>,<parameter_name>=<parameter_value>,<parameter_name>=<parameter_value>,...

Return only the function name and arguments.
Do not include explanations.
Do not repeat the result.
Do not execute the function.
"""

    return prompt


def is_valid_value_prefix(value: str, value_type: str) -> bool:

    if value_type == "string":
        return True

    elif value_type == "integer":
        return re.fullmatch(r"-?\d*", value) is not None

    elif value_type == "number":
        return re.fullmatch(r"-?\d*\.?\d*", value) is not None

    elif value_type == "boolean":
        return "true".startswith(value) or "false".startswith(value)

    elif value_type == "null":
        return "null".startswith(value)

    return False

def mask_invalid_function_tokens(
    logits: list[float],
    generated_ids: list[int],
    model: Small_LLM_Model,
    functions: list[FunctionDefinition],
) -> list[float]:

    generated_text = model.decode(generated_ids)

    valid_functions = [
        function.name
        for function in functions
    ]

    # カンマがない場合
    if "," not in generated_text:

        if generated_text in valid_functions:

            for token_id in range(len(logits)):
                candidate_text = model.decode(
                    generated_ids + [token_id]
                )

                if candidate_text != generated_text + ",":
                    logits[token_id] = float("-inf")

        else:
            for token_id in range(len(logits)):
                candidate_text = model.decode(
                    generated_ids + [token_id]
                )

                if not any(
                    name.startswith(candidate_text)
                    for name in valid_functions
                ):
                    logits[token_id] = float("-inf")

    # カンマがある場合
    else:

        # 最初のカンマより前が関数名
        function_name = generated_text.split(",", 1)[0]

        # 関数定義を取得
        function = next(
            (f for f in functions if f.name == function_name),
            None
        )

        if function is None:
            return logits

        properties = function.parameters

        # 最後のカンマ以降の文字列
                    #if token_id < 100:
                    #    print(
                    #        "candidate_text:", repr(candidate_text),
                    #        "candidate_name:", repr(candidate_name)
                    #    )
        last_part = generated_text.rsplit(",", 1)[1]

        # "=" がない場合：変数名を生成中
        if "=" not in last_part:

            if last_part in properties:

                # 変数名が一致したら "=" だけ許可
                for token_id in range(len(logits)):
                    candidate_text = model.decode(
                        generated_ids + [token_id]
                    )

                    if candidate_text != generated_text + "=":
                        logits[token_id] = float("-inf")

            else:
                for token_id in range(len(logits)):
                    candidate_text = model.decode(
                        generated_ids + [token_id]
                    )

        # 今までの文字列から新しく追加された部分
                    candidate_suffix = candidate_text[len(generated_text):]

        # "=" や "," より前の部分を取り出す
                    candidate_name = candidate_suffix.split("=", 1)[0]
                    candidate_name = candidate_name.split(",", 1)[0]

        # "=" が追加された場合
                    if "=" in candidate_suffix:
                        if candidate_name not in properties:
                            logits[token_id] = float("-inf")

        # "," が追加された場合
                    elif "," in candidate_suffix:
                        logits[token_id] = float("-inf")

        # 引数名を生成途中の場合
                    else:
                        full_candidate_name = last_part + candidate_name

                        if not any(
                            name.startswith(full_candidate_name)
                            for name in properties
                        ):
                            logits[token_id] = float("-inf")

        # "=" がある場合：変数の値を生成中
        else:

            variable_name, value = last_part.split("=", 1)

            if variable_name not in properties:
                return logits

            value_type = properties[variable_name].type

            for token_id in range(len(logits)):
                candidate_text = model.decode(
                    generated_ids + [token_id]
                )

                candidate_value = candidate_text.rsplit("=", 1)[1]

                if not is_valid_value_prefix(
                    candidate_value,
                    value_type
                ):
                    logits[token_id] = float("-inf")

    return logits
