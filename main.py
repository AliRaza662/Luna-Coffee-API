from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import os
import httpx
from openai import OpenAI
import smtplib
from email.mime.text import MIMEText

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
    prompt += "Rule: Do not confirm the order until you have the items, name, and phone number.\n"
    prompt += "Rule: When the order is fully complete, you MUST end your confirmation message with the exact phrase: 'Your pre-order is confirmed.'\n\n"
    prompt += f"FAQ:\n{faq_text}"
    return prompt

# NEW: Email Function
def send_email_alert(order_details):
    sender_email = os.getenv("razzzai45@gmail.com")
    sender_password = os.getenv("mkkwwfxtzcudkcwj")
    receiver_email = os.getenv("mohammadaliraza529@gmail.com")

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

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": get_system_prompt()},
                {"role": "user", "content": user_message}
            ],
            model="openai/gpt-oss-20b"
        )
        
        ai_reply = chat_completion.choices[0].message.content
        
        # NEW: Trigger Email if order is complete
        if "Your pre-order is confirmed" in ai_reply:
            email_body = f"New Luna Coffee Order via Instagram!\n\nAI Confirmation: {ai_reply}"
            send_email_alert(email_body)
            
        return {"reply": ai_reply}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
