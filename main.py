from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import os
import httpx
from openai import OpenAI
import smtplib
from email.mime.text import MIMEText
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
app = FastAPI()

transport = httpx.HTTPTransport(local_address="0.0.0.0")
http_client = httpx.Client(transport=transport)

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    http_client=http_client
)

chat_histories: Dict[str, List[dict]] = {}


class ChatRequest(BaseModel):
    message: str = ""
    user_id: str = "default_user"


def load_faq():
    try:
        with open("faq.txt", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "No FAQ file found."


faq_text = load_faq()


def get_system_prompt():
    prompt = "You are the virtual AI assistant for Luna Coffee, a premium cafe in Karachi.\n"
    prompt += "Your ONLY goal is to process pre-orders. You need 3 things: Items, Name, and Phone Number.\n"
    prompt += "CRITICAL RULE 1: ALWAYS check the previous chat history. If the user has already provided the items, name, or phone number, DO NOT ask for them again.\n"
    prompt += "CRITICAL RULE 2: When asking for the phone number, tell the customer to type it with 'ph:' before the digits (e.g., ph: 03001234567), because Instagram turns plain numbers into contact cards.\n"
    prompt += "CRITICAL RULE 3: When the customer writes 'ph: 03001234567', treat 03001234567 as their phone number.\n"
    prompt += "CRITICAL RULE 4: If you have all 3 things (items, name, phone number), confirm the order and end your message with exactly: 'Your pre-order is confirmed.'\n"
    prompt += "CRITICAL RULE 5: If the user asks a random question, answer it, then remind them what you still need for the order.\n"
    prompt += "CRITICAL RULE 6: If they say cancel or stop, reply: 'No problem at all! Let me know if you need anything else. Have a great day!'\n\n"
    prompt += f"FAQ:\n{faq_text}"
    return prompt


def send_email_alert(order_details):
    sender_email = os.getenv("SENDER_EMAIL")
    sender_password = os.getenv("EMAIL_PASSWORD")
    receiver_email = os.getenv("RECEIVER_EMAIL")

    if not sender_email or not sender_password or not receiver_email:
        logging.info("Email credentials missing. Skipping email.")
        return

    msg = MIMEText(order_details)
    msg["Subject"] = "☕ NEW PRE-ORDER: Luna Coffee"
    msg["From"] = sender_email
    msg["To"] = receiver_email

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender_email, sender_password)
            server.send_message(msg)
        logging.info("Email sent successfully!")
    except Exception as e:
        logging.error(f"Email failed: {e}")


@app.post("/chat")
async def chat(request: ChatRequest):
    user_message = request.message or ""
    user_id = request.user_id or "default_user"

    logging.info(f"Received from {user_id}: {user_message!r}")

    # CRITICAL FIX: Handle empty messages from Instagram contact cards
    if not user_message.strip():
        return {
            "reply": "It looks like Instagram converted your phone number into a contact card, so I couldn't read it. Please type it with 'ph:' before the digits — for example: ph: 03001234567"
        }

    if user_id not in chat_histories:
        chat_histories[user_id] = []

    chat_histories[user_id].append({"role": "user", "content": user_message})

    recent_history = chat_histories[user_id][-10:]
    messages = [{"role": "system", "content": get_system_prompt()}] + recent_history

    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model="openai/gpt-oss-20b",
            temperature=0.3
        )

        ai_reply = chat_completion.choices[0].message.content
        chat_histories[user_id].append({"role": "assistant", "content": ai_reply})

        if "Your pre-order is confirmed" in ai_reply:
            email_body = f"New Order!\nUser ID: {user_id}\n\nAI Confirmation: {ai_reply}"
            send_email_alert(email_body)

        return {"reply": ai_reply}

    except Exception as e:
        logging.error(f"Groq error: {e}")
        return {"error": str(e)}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
