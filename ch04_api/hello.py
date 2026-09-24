# file: ch04_api/hello.py
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()          # read OPENAI_API_KEY from .env
client = OpenAI()      # the client finds the key automatically

resp = client.chat.completions.create(
    model="gpt-5.4-mini",
    messages=[
        {"role": "system", "content": "You are a concise, friendly tutor."},
        {"role": "user", "content": "Explain what an API is in two sentences."},
    ],
)
print(resp.choices[0].message.content)
