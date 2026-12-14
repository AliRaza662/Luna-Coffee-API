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
    prompt += "CRITICAL RULE 1: ALWAYS check previous chat history. If items, name, or phone are already provided, DO NOT ask again.\n"
    prompt += "CRITICAL RULE 2: When asking for the phone number, ALWAYS instruct the customer to type it with an underscore like this: ph: 0300_1234567. This stops Instagram from turning it into a contact card.\n"
    prompt += "CRITICAL RULE 3: If customer sends 'ph: 0300_1234567', treat it as their phone number.\n"
    prompt += "CRITICAL RULE 4: When all 3 details are collected, end your confirmation with exactly: 'Your pre-order is confirmed.'\n"
    prompt += "CRITICAL RULE 5: If they say cancel or stop, reply: 'No problem at all! Let me know if you need anything else. Have a great day!'\n\n"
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

def extract_phone(text: str):
    """
    Accepts formats like:
      ph: 0300_1234567
      0300_1234567
      0300-123-4567
      +92 300 1234567
    Returns clean digits without _, spaces, or dashes (e.g., 03001234567).
    """
    if any(k in text.lower() for k in ["ph", "phone", "number", "contact"]) or re.search(r'\+?\d[\d\s_\-]{8,}\d', text):
        digits = re.sub(r'\D', '', text)  # remove everything except digits
        if len(digits) >= 10:
            return digits
    return None

def extract_name(text: str):
    # Remove phone/ph portions first
    cleaned = re.sub(r'(?i)(ph|phone|number|contact)?\s*[:\-]?\s*(\+?\d[\d\s_\-]{8,}\d)', ' ', text)
    cleaned = re.sub(r'(?i)\b(ph|phone|number)\b\s*[:\-]?', ' ', cleaned).strip()
    cleaned = re.sub(r'[^\w\s]', ' ', cleaned).strip()

    if not cleaned:
        return None

    # Pattern 1: "name is Ali", "name: Ali"
    m = re.search(r'(?i)(?:my\s+)?name\s*(?:is|:|=|-)?\s*([A-Za-z][A-Za-z\s]{0,30})', cleaned)
    if m:
        candidate = m.group(1).strip()
        candidate = re.split(r'\b(ph|phone|number|order|latte|matcha|coffee|time|pickup)\b', candidate, flags=re.I)[0].strip()
        if 1 <= len(candidate) <= 30:
            return candidate.title()

    # Pattern 2: "I am Ali", "This is Ali"
    m = re.search(r'(?i)(?:i\s+am|i\'m|i’m|this\s+is|it\'s|it’s|myself)\s+([A-Za-z][A-Za-z\s]{0,30})', cleaned)
    if m:
        candidate = m.group(1).strip()
        candidate = re.split(r'\b(ph|phone|number|order|latte|matcha|coffee|time|pickup)\b', candidate, flags=re.I)[0].strip()
        if 1 <= len(candidate) <= 30:
            return candidate.title()

    # Pattern 3: plain short name reply (1-3 words, not keywords)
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
            "reply": "It looks like Instagram sent an empty/contact card message. Please type your phone number with an underscore like this: ph: 0300_1234567 so I can read it."
        }

    if user_id not in chat_histories:
        chat_histories[user_id] = []
    if user_id not in order_states:
        order_states[user_id] = {"items": None, "name": None, "phone": None}

    chat_histories[user_id].append({"role": "user", "content": user_message})

    state = recover_state_from_history(user_id)

    # Extract phone (underscores stripped here)
    phone = extract_phone(user_message)
    if phone:
        state["phone"] = phone
        logging.info(f"Phone detected for {user_id}: {phone}")

    # Extract name (also recovered from history)
    name = extract_name(user_message)
    if name:
        state["name"] = name
        logging.info(f"Name detected for {user_id}: {name}")

    # Extract items
    items = extract_items(user_message)
    if items:
        state["items"] = items
        logging.info(f"Items detected for {user_id}: {items}")

    logging.info(f"Current state for {user_id}: {state}")

    # Deterministic confirmation when all 3 exist (no LLM loop)
    if state["items"] and state["name"] and state["phone"]:
        clean_phone = state["phone"]  # already without underscores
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
        send_email_alert(email_body)

        # Reset after order
        order_states[user_id] = {"items": None, "name": None, "phone": None}
        return {"reply": ai_reply}

    # Otherwise, let the AI handle conversation
    state_hint = (
        f"\n[Order state -> items: {state['items']}, name: {state['name']}, "
        f"phone: {state['phone']}]\n"
        "If phone is missing, remind the customer to type it with an underscore like: ph: 0300_1234567.\n"
    )
    recent_history = chat_histories[user_id][-10:]
    messages = [{"role": "system", "content": get_system_prompt() + state_hint}] + recent_history

    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model="openai/gpt-oss-20b",
            temperature=0.3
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
