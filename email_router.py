"""
email_router.py -- Agentic AI Automated Email Fetching and Routing Workflow

This script simulates the workflow where:
1. Support tickets/emails are received in a Manager's inbox.
2. The script logs into the Manager's email (via IMAP).
3. It fetches unread emails, extracts the ticket description.
4. Uses the TicketGenie ML Model to classify and assign priority.
5. Forwards the email to the corresponding department (via SMTP) based on the routing map.

Note: This is a functional prototype. You must replace the dummy credentials
with real company IMAP/SMTP credentials or OAuth2 tokens for production use.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import imaplib
import smtplib
import email
from email.message import EmailMessage
import joblib

from utilities import preprocess_text, determine_priority, suggest_routing

# --- CONFIGURATION (Replace with real company credentials) ---
IMAP_SERVER = "imap.gmail.com"
SMTP_SERVER = "smtp.gmail.com"
MANAGER_EMAIL = "shreya.tech28@gmail.com"
MANAGER_PASSWORD = "YOUR_APP_PASSWORD"  # DO NOT COMMIT REAL PASSWORDS TO GITHUB

# Dummy Team Email Directory
TEAM_EMAILS = {
    "Procurement Team": "shreya.tech28@gmail.com",
    "HR & Payroll Team": "shreya.tech28@gmail.com",
    "IT Web Services Team": "shreya.tech28@gmail.com",
    "Finance & Accounts Team": "shreya.tech28@gmail.com",
    "Inventory / Stores Team": "shreya.tech28@gmail.com",
    "General Support Queue — Manual Review Required": "shreya.tech28@gmail.com"
}
# Default fallback email
DEFAULT_TEAM_EMAIL = "shreya.tech28@gmail.com"

MODEL_PATH = "baseline_model.pkl"

def get_department_email(routing_suggestion):
    """Maps the routing suggestion string to an actual email address."""
    return TEAM_EMAILS.get(routing_suggestion, DEFAULT_TEAM_EMAIL)

def process_and_route_emails(mock_mode=True):
    """
    Main workflow. Set mock_mode=False to actually connect to the mail server.
    """
    print("\n[*] Starting TicketGenie Agentic AI Email Router...")
    
    # Load Model
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")
        return

    if mock_mode:
        print("[!] Running in MOCK mode. Generating dummy manager emails...")
        # Simulate unread emails in manager's inbox
        emails_to_process = [
            {"subject": "Cannot approve purchase order", "body": "PO approval is stuck in pending for the last 3 days.", "from": "employee1@company.com"},
            {"subject": "Payroll Error", "body": "Payroll salary calculation shows wrong overtime amount.", "from": "employee2@company.com"},
            {"subject": "System Crash", "body": "System is completely down, nobody can access ERP.", "from": "employee3@company.com"}
        ]
    else:
        print(f"[*] Connecting to IMAP server ({IMAP_SERVER}) as {MANAGER_EMAIL}...")
        try:
            mail = imaplib.IMAP4_SSL(IMAP_SERVER)
            mail.login(MANAGER_EMAIL, MANAGER_PASSWORD)
            mail.select('inbox')
            
            _, search_data = mail.search(None, 'UNSEEN')
            mail_ids = search_data[0].split()
            
            emails_to_process = []
            for num in mail_ids:
                _, data = mail.fetch(num, '(RFC822)')
                msg = email.message_from_bytes(data[0][1])
                
                subject = msg['subject']
                sender = msg['from']
                body = ""
                
                if msg.is_multipart():
                    for part in msg.walk():
                        if part.get_content_type() == "text/plain":
                            body = part.get_payload(decode=True).decode()
                            break
                else:
                    body = msg.get_payload(decode=True).decode()
                    
                emails_to_process.append({"subject": subject, "body": body, "from": sender})
        except Exception as e:
            print(f"[ERROR] IMAP connection failed: {e}")
            return

    if not emails_to_process:
        print("[*] No new emails found. Exiting.")
        return

    print(f"[*] Found {len(emails_to_process)} new emails. Classifying and routing...\n")

    # Connect to SMTP (if not in mock mode)
    smtp_conn = None
    if not mock_mode:
        try:
            smtp_conn = smtplib.SMTP_SSL(SMTP_SERVER)
            smtp_conn.login(MANAGER_EMAIL, MANAGER_PASSWORD)
        except Exception as e:
            print(f"[ERROR] SMTP connection failed: {e}")
            return

    # Process each email
    for idx, mail_data in enumerate(emails_to_process, 1):
        raw_text = mail_data["body"]
        cleaned_text = preprocess_text(raw_text)
        
        # ML Classification
        predicted_module = model.predict([cleaned_text])[0]
        priority = determine_priority(raw_text)
        routing_suggestion = suggest_routing(predicted_module)
        target_email = get_department_email(routing_suggestion)
        
        print("-" * 50)
        print(f"Ticket #{idx}: {mail_data['subject']}")
        print(f"  Predicted Category : {predicted_module}")
        print(f"  Assigned Priority  : {priority}")
        print(f"  Routing To         : {routing_suggestion} ({target_email})")
        
        # Construct forwarded email
        forward_msg = EmailMessage()
        forward_msg['Subject'] = f"[{priority.upper()}] FW: {mail_data['subject']} (Category: {predicted_module})"
        forward_msg['From'] = MANAGER_EMAIL
        forward_msg['To'] = target_email
        
        body_content = (
            f"--- TicketGenie Agentic AI Automated Routing ---\n"
            f"Original Sender: {mail_data['from']}\n"
            f"Assigned Priority: {priority}\n"
            f"Predicted Module: {predicted_module}\n"
            f"-------------------------------------\n\n"
            f"{raw_text}"
        )
        forward_msg.set_content(body_content)
        
        if not mock_mode and smtp_conn:
            try:
                smtp_conn.send_message(forward_msg)
                print("  [SUCCESS] Email routed successfully via SMTP.")
            except Exception as e:
                print(f"  [FAIL] Failed to route email: {e}")
        else:
            print("  [SUCCESS] (MOCK) Email routed successfully.")

    if smtp_conn:
        smtp_conn.quit()
    if not mock_mode and 'mail' in locals():
        mail.logout()

    print("\n[*] Routing workflow complete.")

if __name__ == "__main__":
    # Changed mock_mode to False to send real emails
    process_and_route_emails(mock_mode=False)
