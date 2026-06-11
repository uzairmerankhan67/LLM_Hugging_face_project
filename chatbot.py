from transformers import pipeline

def main():
    pipe = pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct"
    )

    messages = [
        {"role": "system", "content": "You are a helpful Python tutor."},
        {"role": "user", "content": "Explain what a Python list is with a short example."}
    ]

    result = pipe(messages, max_new_tokens=120)
    print(result)

if __name__ == "__main__":
    main()