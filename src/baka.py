from src.file_handler import (
    load_function_definitions,
    load_test_cases,
)
from src.llm_handler import create_prompt, generate_text
from llm_sdk import Small_LLM_Model



def main() -> None:
    """Load function definitions and test cases."""

    functions = load_function_definitions(
        "data/input/functions_definition.json"
    )

    test_cases = load_test_cases(
        "data/input/function_calling_tests.json"
    )

     # Initialize the LLM.
    model = Small_LLM_Model(device="cpu")
    test_case = test_cases[1]

    prompt = create_prompt(
        test_case.prompt,
        functions,
    )

    result = generate_text(
        model,
        prompt,
        functions,
        max_tokens=100,
    )


    print("\nUser request:", test_case.prompt)
    print("LLM output:")
    print(result)


if __name__ == "__main__":
    main()
