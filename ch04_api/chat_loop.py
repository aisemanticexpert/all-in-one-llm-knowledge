# file: ch04_api/chat_loop.py
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

history = [{"role": "system", "content": "You are a helpful assistant."}]

while True:
    user_text = input("You: ")
    if user_text.lower() in {"quit", "exit"}:
        break
    history.append({"role": "user", "content": user_text})
    resp = client.chat.completions.create(model="gpt-5.4-mini", messages=history)
    reply = resp.choices[0].message.content
    history.append({"role": "assistant", "content": reply})  # remember it!
    print("Bot:", reply)
