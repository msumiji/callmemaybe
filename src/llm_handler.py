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

        # すべてのトークンが無効なら生成を中止
        if all(x == float("-inf") for x in logits):
            print("ERROR: All tokens are masked!")
            break

        next_token_id = max(
            range(len(logits)),
            key=lambda i: logits[i],
        )

        if next_token_id == 151645:
            print("EOS detected")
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
        return re.fullmatch(r"-?\d*(\.\d{0,1})?", value) is not None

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

    valid_functions = [
        function.name
        for function in functions
    ]

    for token_id in range(len(logits)):
        candidate_text = model.decode(
            generated_ids + [token_id]
        )

        if "," not in candidate_text:

            if not any(
                name.startswith(candidate_text)
                for name in valid_functions
            ):
                logits[token_id] = float("-inf")

        else:
            function_name = candidate_text.split(",", 1)[0]

            function = next(
                (f for f in functions if f.name == function_name),
                None
            )

            if function is None:
                logits[token_id] = float("-inf")
                continue
            parts = candidate_text.split(",")
            properties = function.parameters
            comma_count = candidate_text.count(",")
            if comma_count > len(properties):
                if token_id != 151645:
                    logits[token_id] = float("-inf")
                    continue
            invalid = False
            for part in parts[1:-1]:
                if "=" not in part or part.split("=", 1)[0] not in properties:
                    invalid = True
                    break
            if invalid:
                logits[token_id] = float("-inf")
                continue
            last_part = candidate_text.rsplit(",", 1)[1]
            if last_part.count("=") > 1:
                logits[token_id] = float("-inf")
                continue
            if "=" not in last_part:
                if not any(
                    name.startswith(last_part)
                    for name in properties
                ):
                    logits[token_id] = float("-inf")

            else:
                variable_name, value = last_part.split("=", 1)

                if variable_name not in properties:
                    logits[token_id] = float("-inf")
                    continue

                value_type = properties[variable_name].type

                if not is_valid_value_prefix(value, value_type):
                    logits[token_id] = float("-inf")
                    continue
                # すべての引数がそろっている場合はEOSだけ許可
                arguments = {}

                for part in parts[1:]:
                    if "=" not in part:
                        continue

                    variable_name, value = part.split("=", 1)

                    if variable_name in properties:
                        arguments[variable_name] = value

# すべての引数が存在し、値が空でない場合だけ終了を許可
                all_arguments_completed = (
                    set(arguments.keys()) == set(properties.keys())
                    and all(value != "" for value in arguments.values())
                )

                if all_arguments_completed:
                    if token_id != 151645:
                        logits[token_id] = float("-inf")
                    continue
                if token_id == 151645 or token_id == 151643:
                    if not all_arguments_completed:
                        logits[token_id] = float("-inf")
                    continue
    return logits
