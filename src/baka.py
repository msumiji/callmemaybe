import json

from llm_sdk import Small_LLM_Model
from src.llm_handler import generate_text


def main() -> None:
    """Ask the LLM a calculation question and parse its JSON response."""

    model = Small_LLM_Model(device="cpu")

    prompt = """
Answer the following calculation question.
Return only a JSON object with two keys:
"question" and "answer".

Question: What is 25 + 37?

JSON:
"""

    result = generate_text(model, prompt, max_tokens=80)

    print("LLM output:")
    print(result)

    try:
        data = json.loads(result)
        print("\nParsed JSON:")
        print(data)
        print("\nAnswer:", data["answer"])
    except json.JSONDecodeError:
        print("\nThe LLM did not generate valid JSON.")


if __name__ == "__main__":
    main()
