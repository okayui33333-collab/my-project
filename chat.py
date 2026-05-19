"""
Multi-turn chat with conversation history using the Anthropic API.
"""
import os
import sys
import anthropic


def create_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)
    return anthropic.Anthropic(api_key=api_key)


def chat(
    client: anthropic.Anthropic,
    messages: list[dict],
    system: str,
    model: str = "claude-opus-4-7",
    max_tokens: int = 4096,
) -> str:
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=[
            {
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=messages,
    )
    return next(block.text for block in response.content if block.type == "text")


def main() -> None:
    client = create_client()

    system = (
        "You are a helpful assistant. "
        "You have access to the full conversation history and can refer to anything said earlier."
    )

    messages: list[dict] = []

    print("Chat started. Type 'quit' or 'exit' to end, 'history' to show conversation history.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        if user_input.lower() == "history":
            if not messages:
                print("(No conversation history yet)\n")
            else:
                print("\n--- Conversation History ---")
                for msg in messages:
                    role = "You" if msg["role"] == "user" else "Assistant"
                    content = msg["content"] if isinstance(msg["content"], str) else str(msg["content"])
                    print(f"{role}: {content[:200]}{'...' if len(content) > 200 else ''}")
                print("--- End of History ---\n")
            continue

        messages.append({"role": "user", "content": user_input})

        try:
            reply = chat(client, messages, system)
        except anthropic.APIError as e:
            print(f"API error: {e}", file=sys.stderr)
            messages.pop()
            continue

        messages.append({"role": "assistant", "content": reply})
        print(f"Assistant: {reply}\n")


if __name__ == "__main__":
    main()
