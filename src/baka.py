from src.file_handler import load_function_definitions


def main() -> None:
    """Load and display function definitions."""

    functions = load_function_definitions(
        "data/input/functions_definition.json"
    )

    for function in functions:
        print("Function:", function.name)
        print("Description:", function.description)
        print("Parameters:", function.parameters)
        print()


if __name__ == "__main__":
    main()
