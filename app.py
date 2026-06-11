from transformers import pipeline

def main():
    generator = pipeline(
        task="text-generation",
        model="distilgpt2"
    )

    prompt = "Python is useful because"
    result = generator(
        prompt,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.8
    )

    print("Prompt:")
    print(prompt)
    print("\nGenerated text:")
    print(result[0]["generated_text"])

if __name__ == "__main__":
    main()