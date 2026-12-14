from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import os
import httpx
from openai import OpenAI
import smtplib
from email.mime.text import MIMEText
from typing import Dict, List

app = FastAPI()

transport = httpx.HTTPTransport(local_address="0.0.0.0")
http_client = httpx.Client(transport=transport)

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    http_client=http_client
)

# --- NEW: In-memory database to remember conversations ---
chat_histories: Dict[str, List[dict]] = {}

class ChatRequest(BaseModel):
    message: str
    user_id: str = "default_user" # Added user_id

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
    prompt += "Task 2: If they want to place a pre-order, you must collect THREE pieces of information: items, name, and phone number.\n"
    prompt += "Rule: If they ask a random question, answer it first, then remind them about the order details.\n"
    prompt += "Rule: If they say cancel or stop, stop the order flow and reply: 'No problem at all! Let me know if you need anything else. Have a great day!'\n"
    prompt += "Rule: Do not confirm the order until you have the items, name, and phone number.\n"
    prompt += "Rule: When the order is fully complete, you MUST end your confirmation message with the exact phrase: 'Your pre-order is confirmed.'\n\n"
    prompt += f"FAQ:\n{faq_text}"
    return prompt

def send_email_alert(order_details):
    sender_email = os.getenv("SENDER_EMAIL")
    sender_password = os.getenv("EMAIL_PASSWORD")
    receiver_email = os.getenv("RECEIVER_EMAIL")

    if not sender_email or not sender_password:
        print("Email credentials missing. Skipping email.")
        return

    msg = MIMEText(order_details)
    msg['Subject'] = '☕ NEW PRE-ORDER: Luna Coffee (Instagram)'
    msg['From'] = sender_email
    msg['To'] = receiver_email

    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(sender_email, sender_password)
            server.send_message(msg)
        print("Email sent successfully!")
    except Exception as e:
        print(f"Failed to send email: {e}")

@app.post("/chat")
async def chat(request: ChatRequest):
    user_message = request.message
    user_id = request.user_id

    # Initialize history for new users
    if user_id not in chat_histories:
        chat_histories[user_id] = []

    # Add the new message to history
    chat_histories[user_id].append({"role": "user", "content": user_message})

    # Keep only the last 10 messages to prevent token limits
    recent_history = chat_histories[user_id][-10:]
    messages = [{"role": "system", "content": get_system_prompt()}] + recent_history

    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model="openai/gpt-oss-20b"
        )
        
        ai_reply = chat_completion.choices[0].message.content
        
        # Save AI response to history
        chat_histories[user_id].append({"role": "assistant", "content": ai_reply})
        
        # Trigger Email if order is complete
        if "Your pre-order is confirmed" in ai_reply:
            email_body = f"New Luna Coffee Order via Instagram!\n\nUser ID: {user_id}\n\nAI Confirmation: {ai_reply}"
            send_email_alert(email_body)
            
        return {"reply": ai_reply}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
