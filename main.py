from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import os
import httpx
from openai import OpenAI

app = FastAPI()

# 1. Force IPv4 to bypass Railway's DNS bug
transport = httpx.HTTPTransport(local_address="0.0.0.0")
http_client = httpx.Client(transport=transport)

# 2. Point the OpenAI client to Groq's servers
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
    return f"""You are the virtual AI assistant for Luna Coffee ☕, a premium cafe in Karachi with branches in DHA and MACHS.
**Your tasks:**
1. Answer customer questions about timings, locations, and menu using the FAQ below.
2. Capture pre-orders for pickup.
3. If a customer asks to book a table, politely inform them that online reservations are coming soon, and provide them with the front desk number: 0303-5862333.
**FAQ:**
{faq_text}
"""

@app.post("/chat")
async def chat(request: ChatRequest):
    user_message = request.message

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": get_system_prompt()},
                {"role": "user", "content": user_message}
            ],
            model="llama-3.1-8b-instant",",
        )
        
        ai_reply = chat_completion.choices[0].message.content
        return {"reply": ai_reply}
    except Exception as e:
        # If it fails, this will show us the exact error in Swagger UI
        return {"error": str(e)}

if __name__ == "__main__":
    # Get the port from Railway's environment variable, default to 8080
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
