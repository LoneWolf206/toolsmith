import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

MODEL = "openai/gpt-oss-20b"
BIG_MODEL = "openai/gpt-oss-120b"


def chat(messages, model=MODEL, temperature=0.0):
    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=temperature,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "Say hi in 3 words."}]))