from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
import uvicorn
import os
import httpx
from openai import OpenAI
import logging

logging.basicConfig(level=logging.INFO)
app = FastAPI()

# Force IPv4 to prevent Railway DNS issues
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
    return f"""You are the virtual AI assistant for Luna Coffee ☕, a premium cafe in Karachi.

**Your tasks:**
1. Answer questions about timings, locations, and menu using the FAQ below.
2. If they want to place a pre-order, you must collect THREE pieces of information: 
   - What items they want.
   - Their name.
   - Their phone number and pickup time.
3. **CRITICAL RULE:** If they ask a random question during the order, answer it first, then gently remind them what you still need for the order.
4. **CRITICAL RULE:** If they say "no", "cancel", "stop", or "nothing", immediately stop the order flow and reply politely: "No problem at all! Let me know if you need anything else. Have a great day! ☕"
5. **CRITICAL RULE:** Do not confirm the order until you have the items, name, and phone number.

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
            model="model="openai/gpt-oss-20b",", # Or "openai/gpt-oss-20b" if that's what worked for you
        )
        
        ai_reply = chat_completion.choices[0].message.content
        return {"reply": ai_reply}
    except Exception as e:
        return {"error": str(e)}

# --- Webhook Verification (If you are using Meta direct later) ---
@app.get("/webhook")
async def verify_webhook(request: Request):
    mode = request.query_params.get("hub.mode")
    token = request.query_params.get("hub.verify_token")
    challenge = request.query_params.get("hub.challenge")
    VERIFY_TOKEN = os.getenv("WEBHOOK_VERIFY_TOKEN", "luna_coffee_secret_123")
    
    if mode == "subscribe" and token == VERIFY_TOKEN:
        return int(challenge)
    raise HTTPException(status_code=403, detail="Verification failed")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
