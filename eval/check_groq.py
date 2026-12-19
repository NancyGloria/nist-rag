import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()


def list_models():
    try:
        from groq import Groq
        ids = sorted(m.id for m in Groq().models.list().data)
        print("Models your key can see:")
        for model_id in ids:
            print("  ", model_id)
    except Exception as e:
        print(f"Could not list models automatically ({type(e).__name__}: {e}).")
        print("Open https://console.groq.com/docs/models in your browser instead.")


def test_call(model):
    from langchain_groq import ChatGroq

    llm = ChatGroq(model=model, temperature=0, max_retries=1, timeout=60)
    t0 = time.perf_counter()
    msg = llm.invoke("In one short sentence, what is retrieval-augmented generation?")
    seconds = time.perf_counter() - t0
    print(f"\nModel: {model}")
    print(f"Time: {seconds:.1f}s")
    print(f"Reply: {msg.content}")
    print(f"Token usage: {msg.response_metadata.get('token_usage')}")


if __name__ == "__main__":
    print("API key found:", "yes" if os.getenv("GROQ_API_KEY") else "NO (check your .env file)")
    if not os.getenv("GROQ_API_KEY"):
        sys.exit(1)
    if len(sys.argv) == 1:
        list_models()
    else:
        for model in sys.argv[1:]:
            try:
                test_call(model)
            except Exception as e:
                print(f"\nModel: {model}\nFAILED: {type(e).__name__}: {str(e)[:300]}")