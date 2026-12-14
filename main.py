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
import re
import threading

logging.basicConfig(level=logging.INFO)
app = FastAPI()

transport = httpx.HTTPTransport(local_address="0.0.0.0")
http_client = httpx.Client(transport=transport)

# Added timeout=8.0 so Groq never exceeds ManyChat's 10s limit
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    http_client=http_client,
    timeout=8.0
)

chat_histories: Dict[str, List[dict]] = {}
order_states: Dict[str, dict] = {}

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
    prompt += "Answer FAQ questions using the FAQ below.\n"
    prompt += "For pre-orders, collect items, customer name, and phone number.\n"
    prompt += "CRITICAL RULE 1: The order state is provided below. If phone is not None, DO NOT ask for phone again. If name is not None, DO NOT ask for name again. If items is not None, DO NOT ask for items again. ONLY ask for missing fields.\n"
    prompt += "CRITICAL RULE 2: When asking for the phone number, instruct the customer to type it with an underscore like this: ph: 0300_1234567.\n"
    prompt += "CRITICAL RULE 3: When all 3 details are collected, end your confirmation with exactly: 'Your pre-order is confirmed.'\n"
    prompt += "CRITICAL RULE 4: If they say cancel or stop, reply: 'No problem at all! Let me know if you need anything else. Have a great day!'\n\n"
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
        # timeout=15 so background thread exits cleanly if Railway blocks SMTP
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as server:
            server.login(sender_email, sender_password)
            server.send_message(msg)
        logging.info("Email sent successfully!")
    except Exception as e:
        logging.error(f"Email failed: {e}")

def extract_phone(text: str):
    if any(k in text.lower() for k in ["ph", "phone", "number", "contact"]) or re.search(r'\+?\d[\d\s_\-]{8,}\d', text):
        digits = re.sub(r'\D', '', text)
        if len(digits) >= 10:
            return digits
    return None

def extract_name(text: str):
    cleaned = re.sub(r'(?i)(ph|phone|number|contact)?\s*[:\-]?\s*(\+?\d[\d\s_\-]{8,}\d)', ' ', text)
    cleaned = re.sub(r'(?i)\b(ph|phone|number)\b\s*[:\-]?', ' ', cleaned).strip()
    cleaned = re.sub(r'[^\w\s]', ' ', cleaned).strip()

    if not cleaned:
        return None

    m = re.search(r'(?i)(?:my\s+)?name\s*(?:is|:|=|-)?\s*([A-Za-z][A-Za-z\s]{0,30})', cleaned)
    if m:
        candidate = m.group(1).strip()
        candidate = re.split(r'\b(ph|phone|number|order|latte|matcha|coffee|time|pickup)\b', candidate, flags=re.I)[0].strip()
        if 1 <= len(candidate) <= 30:
            return candidate.title()

    m = re.search(r'(?i)(?:i\s+am|i\'m|i’m|this\s+is|it\'s|it’s|myself)\s+([A-Za-z][A-Za-z\s]{0,30})', cleaned)
    if m:
        candidate = m.group(1).strip()
        candidate = re.split(r'\b(ph|phone|number|order|latte|matcha|coffee|time|pickup)\b', candidate, flags=re.I)[0].strip()
        if 1 <= len(candidate) <= 30:
            return candidate.title()

    words = cleaned.split()
    keywords = [
        "latte", "matcha", "coffee", "frappe", "sandwich", "dessert", "v60",
        "order", "want", "pre-order", "preorder", "menu", "time", "open",
        "close", "where", "location", "branch", "hours", "hi", "hello", "hey",
        "yes", "no", "ok", "okay", "thanks", "thank", "cancel", "stop"
    ]
    if 1 <= len(words) <= 3 and all(re.fullmatch(r'[A-Za-z]+', w) for w in words):
        if not any(w.lower() in keywords for w in words):
            return " ".join(words).title()

    return None

def extract_items(text: str):
    cleaned = re.sub(r'(?i)(ph|phone|number|contact)?\s*[:\-]?\s*(\+?\d[\d\s_\-]{8,}\d)', ' ', text)
    cleaned = re.sub(r'(?i)\b(ph|phone|number)\b\s*[:\-]?', ' ', cleaned).strip()
    keywords = [
        "latte", "matcha", "coffee", "frappe", "sandwich", "dessert", "v60",
        "order", "want", "pre-order", "preorder", "cappuccino", "espresso", "mocha"
    ]
    if any(k in cleaned.lower() for k in keywords):
        return cleaned.strip()
    return None

def recover_state_from_history(user_id: str):
    state = order_states.setdefault(user_id, {"items": None, "name": None, "phone": None})
    for msg in chat_histories.get(user_id, []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if not state["phone"]:
            p = extract_phone(content)
            if p:
                state["phone"] = p
        if not state["name"]:
            n = extract_name(content)
            if n:
                state["name"] = n
        if not state["items"]:
            it = extract_items(content)
            if it:
                state["items"] = it
    return state

@app.post("/chat")
async def chat(request: ChatRequest):
    user_message = (request.message or "").strip()
    user_id = request.user_id or "default_user"

    logging.info(f"Received from {user_id}: {user_message!r}")

    if not user_message:
        return {
            "reply": "It looks like Instagram sent an empty message. Please type your phone number with an underscore like this: ph: 0300_1234567"
        }

    if user_id not in chat_histories:
        chat_histories[user_id] = []
    if user_id not in order_states:
        order_states[user_id] = {"items": None, "name": None, "phone": None}

    chat_histories[user_id].append({"role": "user", "content": user_message})

    state = recover_state_from_history(user_id)

    phone = extract_phone(user_message)
    if phone:
        state["phone"] = phone
        logging.info(f"Phone detected for {user_id}: {phone}")

    name = extract_name(user_message)
    if name:
        state["name"] = name
        logging.info(f"Name detected for {user_id}: {name}")

    items = extract_items(user_message)
    if items:
        state["items"] = items
        logging.info(f"Items detected for {user_id}: {items}")

    logging.info(f"Current state for {user_id}: {state}")

    # Deterministic confirmation when all 3 exist
    if state["items"] and state["name"] and state["phone"]:
        clean_phone = state["phone"]
        ai_reply = (
            f"Thank you {state['name']}! Your pre-order for {state['items']} is confirmed. "
            f"We have your phone number ({clean_phone}). Your pre-order is confirmed."
        )
        chat_histories[user_id].append({"role": "assistant", "content": ai_reply})

        email_body = (
            f"New Luna Coffee Order!\n\n"
            f"User ID: {user_id}\n"
            f"Name: {state['name']}\n"
            f"Phone: {clean_phone}\n"
            f"Items: {state['items']}\n\n"
            f"AI Confirmation: {ai_reply}"
        )

        # NON-BLOCKING: send email in background so ManyChat gets reply immediately
        threading.Thread(target=send_email_alert, args=(email_body,), daemon=True).start()

        # Reset state after confirming
        order_states[user_id] = {"items": None, "name": None, "phone": None}
        chat_histories[user_id] = []

        return {"reply": ai_reply}

    # If phone and name are present but items is missing, ask directly
    if state["phone"] and state["name"] and not state["items"]:
        reply = "What items would you like to pre-order? (e.g., 2 matcha lattes, 1 cappuccino)"
        chat_histories[user_id].append({"role": "assistant", "content": reply})
        return {"reply": reply}

    # Otherwise use LLM with strict state hint
    state_hint = (
        f"\n[ORDER STATE: items={state['items']}, name={state['name']}, phone={state['phone']}]\n"
        "IMPORTANT: If phone is already provided (not None), NEVER ask for phone again. "
        "If name is already provided, NEVER ask for name again. "
        "Only ask for missing fields.\n"
    )
    recent_history = chat_histories[user_id][-10:]
    messages = [{"role": "system", "content": get_system_prompt() + state_hint}] + recent_history

    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model="openai/gpt-oss-20b",
            temperature=0.2
        )
        ai_reply = chat_completion.choices[0].message.content
        chat_histories[user_id].append({"role": "assistant", "content": ai_reply})
        return {"reply": ai_reply}
    except Exception as e:
        logging.error(f"Groq error: {e}")
        return {"reply": "Sorry, I had a technical issue. Please try again."}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
