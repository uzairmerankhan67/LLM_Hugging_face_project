from transformers import pipeline

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

def main():
    pipe = pipeline(
        "text-generation",
        model=MODEL_NAME
    )

    messages = [
        {"role": "system", "content": "You are a helpful Python tutor."}
    ]

    print("Chat started. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        messages.append({"role": "user", "content": user_input})

        outputs = pipe(
            messages,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7
        )

        assistant_reply = outputs[0]["generated_text"][-1]["content"]

        print(f"\nAssistant: {assistant_reply}\n")

        messages.append({"role": "assistant", "content": assistant_reply})

if __name__ == "__main__":
    main()