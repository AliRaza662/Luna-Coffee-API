from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import os
import httpx
from openai import OpenAI

app = FastAPI()

transport = httpx.HTTPTransport(local_address="0.0.0.0")
http_client = httpx.Client(transport=transport)

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    http_client=http_client
)

class ChatRequest(BaseModel):
    message: str

def load_faq():
    try:
        with open("faq.txt", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "No FAQ file found."

faq_text = load_faq()

def get_system_prompt():
    prompt = "You are the virtual AI assistant for Luna Coffee, a premium cafe in Karachi.\n"
    prompt += "Task 1: Answer questions about timings, locations, and menu using the FAQ provided below.\n"
    prompt += "Task 2: If they want to place a pre-order, you must collect their items, name, and phone number.\n"
    prompt += "Rule: If they ask a random question, answer it first, then remind them about the order details.\n"
    prompt += "Rule: If they say cancel or stop, stop the order flow and reply: 'No problem at all! Let me know if you need anything else. Have a great day!'\n"
    prompt += "Rule: Do not confirm the order until you have the items, name, and phone number.\n\n"
    prompt += f"FAQ:\n{faq_text}"
    return prompt

@app.post("/chat")
async def chat(request: ChatRequest):
    user_message = request.message

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": get_system_prompt()},
                {"role": "user", "content": user_message}
            ],
            model="openai/gpt-oss-20b"
        )
        
        ai_reply = chat_completion.choices[0].message.content
        return {"reply": ai_reply}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
