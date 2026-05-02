"""
api_prototype.py -- TicketGenie REST API

Flask-based API that accepts raw ticket text and returns predictions.
Also serves as the backend for the Manager and Department dashboards,
storing routed tickets in-memory for the prototype.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
from datetime import datetime
import imaplib
import email
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

from utilities import preprocess_text, determine_priority, suggest_routing

app = Flask(__name__)
CORS(app)

MODEL_PATH = "baseline_model.pkl"
model = None

# --- Database & Config ---
IMAP_SERVER = "imap.gmail.com"
MANAGER_EMAIL = "shreya.tech28@gmail.com"
MANAGER_PASSWORD = "YOUR_APP_PASSWORD" # DO NOT PUSH REAL APP PASSWORDS TO GITHUB

DB = {
    "manager_inbox": [], # Fetched live from IMAP
    "department_inboxes": [] # Stores routed tickets
}

# Priority sorting helper
PRIORITY_RANK = {"Urgent": 1, "High": 2, "Medium": 3, "Low": 4}


def load_model():
    global model
    if model is None:
        model = joblib.load(MODEL_PATH)
    return model


@app.route("/manager/inbox", methods=["GET"])
def get_manager_inbox():
    """Fetches LIVE unread emails from the manager's Gmail inbox."""
    try:
        mail = imaplib.IMAP4_SSL(IMAP_SERVER)
        mail.login(MANAGER_EMAIL, MANAGER_PASSWORD)
        mail.select('inbox')
        
        _, search_data = mail.search(None, 'UNSEEN')
        mail_ids = search_data[0].split()
        
        DB["manager_inbox"] = [] # Reset and load fresh unread
        for idx, num in enumerate(mail_ids):
            _, data = mail.fetch(num, '(RFC822)')
            msg = email.message_from_bytes(data[0][1])
            
            subject = str(msg.get('subject', '(No Subject)'))
            sender = str(msg.get('from', '(Unknown Sender)'))
            body = ""
            
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        payload = part.get_payload(decode=True)
                        if payload:
                            body = payload.decode(errors='ignore')
                        break
            else:
                payload = msg.get_payload(decode=True)
                if payload:
                    body = payload.decode(errors='ignore')
                    
            DB["manager_inbox"].append({
                "id": idx + 1,
                "subject": subject,
                "body": body,
                "from": sender,
                "status": "unread"
            })
        mail.logout()
    except Exception as e:
        print(f"[IMAP Error] Failed to fetch emails: {e}")
        
    return jsonify(DB["manager_inbox"])


@app.route("/manager/route_all", methods=["POST"])
def route_all_emails():
    """Reads all unread manager emails, classifies them, and routes to departments."""
    m = load_model()
    routed_count = 0
    
    for email in DB["manager_inbox"]:
        if email["status"] == "unread":
            # Classify
            cleaned = preprocess_text(email["body"])
            predicted_module = m.predict([cleaned])[0]
            priority = determine_priority(email["body"])
            routing = suggest_routing(predicted_module)
            
            # Create routed ticket
            routed_ticket = {
                "id": email["id"],
                "subject": email["subject"],
                "body": email["body"],
                "from": email["from"],
                "predicted_module": predicted_module,
                "priority": priority,
                "department": routing,
                "timestamp": datetime.utcnow().isoformat()
            }
            DB["department_inboxes"].append(routed_ticket)
            email["status"] = "routed"
            routed_count += 1

    return jsonify({"message": f"Successfully routed {routed_count} tickets to departments."})


@app.route("/department/inbox", methods=["GET"])
def get_department_inbox():
    """Returns tickets routed to a specific department, sorted by priority."""
    dept = request.args.get("dept")
    if not dept:
        return jsonify({"error": "Department not specified"}), 400
        
    # Filter by department
    dept_tickets = [t for t in DB["department_inboxes"] if t["department"] == dept]
    
    # Sort by priority
    dept_tickets.sort(key=lambda x: PRIORITY_RANK.get(x["priority"], 99))
    
    return jsonify(dept_tickets)


@app.route("/predict", methods=["POST"])
def predict():
    """Classify a single ticket (for manual entry testing)."""
    data = request.get_json(force=True)
    ticket_text = data.get("ticket_text", "")

    if not ticket_text.strip():
        return jsonify({"error": "ticket_text is required"}), 400

    m = load_model()
    cleaned = preprocess_text(ticket_text)
    predicted_module = m.predict([cleaned])[0]
    priority = determine_priority(ticket_text)
    routing = suggest_routing(predicted_module)

    return jsonify({
        "input_text": ticket_text,
        "ticket_category": predicted_module,
        "ticket_priority": priority,
        "routing_suggestion": routing
    })

if __name__ == "__main__":
    print("\n[*] TicketGenie Backend API starting ...")
    app.run(host="127.0.0.1", port=5000, debug=True)
