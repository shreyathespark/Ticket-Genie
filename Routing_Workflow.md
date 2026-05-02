# Agentic AI Routing Workflow

This document details the exact sequence of events that the TicketGenie Agentic AI executes when triaging incoming support requests. It outlines how a raw email is transformed into a categorized, prioritized, and correctly assigned ticket in a Department's queue.

---

## 1. 📥 Ingestion Phase (Live Inbox Monitoring)
**Trigger:** The system monitors the centralized Manager Support Inbox (`shreya.tech28@gmail.com`).
* **Action**: The backend (`api_prototype.py` / `email_router.py`) securely connects to the Google Mail server via **IMAP** using an App Password.
* **Extraction**: It fetches only **UNREAD** emails, parsing out the `Subject`, `Sender Address`, and raw `Body` text of the email, ignoring complex HTML wrappers or attachments.

## 2. 🛡️ Preprocessing & Anonymization Phase
**Trigger:** An unread email string is passed to the ML pipeline.
* **Text Normalization**: The text is converted to lowercase. Unnecessary punctuation, special characters, and numbers are stripped out.
* **PII Masking**: Custom Regular Expressions (Regex) scan the text for sensitive information (like phone numbers, specific company names, or email addresses) and mask them to ensure data privacy before the ML model reads the data.

## 3. 🧠 Artificial Intelligence Phase (Classification)
**Trigger:** Cleaned text is passed to the Scikit-Learn predictive model.
* **TF-IDF Vectorization**: The words in the ticket are converted into a statistical matrix, highlighting the most "important" technical terms in the email (e.g., "Crystal Invoice", "Salary", "Yarn").
* **Machine Learning Prediction**: The trained Logistic Regression model evaluates the vector against historical patterns. It outputs a predicted **Category Module** (e.g., `FA`, `Payroll`, `Invy`, `Web Approval`).

## 4. 🚨 Priority Assignment Logic
**Trigger:** The raw email text is scanned against a priority ruleset.
* The Agentic AI performs a keyword severity scan independent of the ML model.
* **Urgent**: Detected keywords like `"system down"`, `"crash"`, `"completely down"`.
* **High**: Detected keywords like `"urgent"`, `"stuck"`, `"critical"`.
* **Medium**: Detected keywords like `"error"`, `"wrong"`, `"issue"`.
* **Low**: Fallback for standard queries, requests, and general help.

## 5. 🔀 Agentic Routing Phase
**Trigger:** The Category Module is mapped to a physical Support Team.
* The system utilizes a predefined `ROUTING_MAP` located in `utilities.py`.
* Example Mappings:
  * `Payroll` & `HR` ➡️ **HR & Payroll Team**
  * `FA`, `GST`, `TDS` ➡️ **Finance & Accounts Team**
  * `Web Approval`, `Mail` ➡️ **IT Web Services Team**
  * `PO`, `PR` ➡️ **Procurement Team**
  * *Unknown/Other* ➡️ **General Support Queue** (Flagged for Manual Review)

## 6. 🎯 Delivery Phase (Multi-Dashboard)
**Trigger:** The ticket is fully processed and ready for dispatch.
* **Status Update**: The original email in the Manager Inbox is flagged as `routed` so it is not processed twice.
* **Department Dashboards**: The ticket is pushed to the target Department's specific dashboard.
* **Priority Sorting**: When a department (e.g., `hr@yourcompany.com`) logs into the secure Firebase portal, they see their specific tickets **automatically sorted by Priority**, guaranteeing that `Urgent` tickets are at the very top of their screen, ready for immediate resolution.

---

### Workflow Visualization Diagram

```text
[ Manager Inbox (IMAP) ] 
       │
       ▼
( Fetch Unread Emails )
       │
       ▼
[ Preprocessing & PII Masking ]
       │
       ├────────────┐
       ▼            ▼
[ ML Classifier ]  [ Priority Keyword Scan ]
(Predicts: "PO")   (Predicts: "High")
       │            │
       └─────┬──────┘
             ▼
[ Routing Map Dictionary ]
(PO -> Procurement Team)
             │
             ▼
[ Firebase Department Dashboard ]
(Ticket appears in Procurement Queue, Sorted by Priority)
```
