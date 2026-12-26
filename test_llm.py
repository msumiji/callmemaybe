from llm_sdk import Small_LLM_Model


def main() -> None:
    model = Small_LLM_Model(device="cpu")

    text = "What is the capital of Japan?"
    input_ids = model.encode(text)

    print("Input:", text)
    print("Token IDs:", input_ids.tolist())

    logits = model.get_logits_from_input_ids(
        input_ids[0].tolist()
    )

    print("Logits length:", len(logits))
    print("First 10 logits:", logits[:10])

    print("LLM test completed!")


if __name__ == "__main__":
    main()
