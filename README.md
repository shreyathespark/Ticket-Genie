# TicketGenie – Agentic AI Ticket Router

## Overview

TicketGenie is a fully functional Agentic AI prototype designed to automatically read, classify, and autonomously route internal support and QA tickets without human intervention. By acting as an intelligent agent leveraging Machine Learning (ML), Natural Language Processing (NLP), and Live IMAP email integration, TicketGenie monitors a central manager's inbox, reduces manual triage effort, ensures consistent ticket categorization, and drastically accelerates response times across the company.

This project was built to solve the bottleneck of manually reading and assigning support emails in a complex ERP ecosystem.

---

## 🚀 Key Features

1. **Live IMAP Integration**: Connects securely to the Manager's live Gmail inbox to fetch unread support emails in real-time.
2. **Firebase Authentication**: Enterprise-grade security. Only authorized users and departments can log into the TicketGenie web portal.
3. **Automatic Classification**: Predicts the exact module/issue category (e.g., Procurement, HR, IT) based on the raw email description using Machine Learning (Scikit-Learn).
4. **Smart Prioritization**: Automatically flags tickets as `Urgent`, `High`, `Medium`, or `Low` based on critical keyword detection.
5. **Agentic Routing & Multi-Dashboard**:
   - **Manager View**: Sees the incoming live inbox. With one click, the Agentic AI automatically analyzes and routes all emails.
   - **Department View**: Different departments (e.g., `hr@...`, `it@...`) log in to see only the emails routed specifically to them, strictly sorted by priority.

---

## 🏗 Project Architecture

| File | Description |
| :--- | :--- |
| `baseline_pipeline.py` | Data anonymization, preprocessing, and training of the TF-IDF + Logistic Regression baseline model. |
| `enhanced_pipeline.py` | Advanced pipeline that uses Sentence-Transformer embeddings and combines statistical models with rule-based LLM-style logic for higher accuracy. |
| `api_prototype.py` | Flask REST API backend. It handles IMAP live-fetching, triggers the ML model classification, and acts as the in-memory router for the dashboards. |
| `ui_demo.html` | Beautiful, interactive frontend built with Glassmorphism UI. Features Firebase Auth, Manager Dashboards, and Department Queues. |
| `email_router.py` | Standalone backend script for pure automated SMTP email forwarding (alternative to the UI dashboard routing). |
| `test_new_tickets.py` | Automated testing script that generates and classifies 25 synthetic unseen tickets to validate the model's real-world performance. |
| `utilities.py` | Shared utility functions (text preprocessing, priority logic, routing map). |

---

## 🛠 Setup & Installation

### 1. Install Dependencies
Ensure you have Python 3.9+ installed. Install the required ML and backend libraries:
```bash
pip install pandas scikit-learn flask flask-cors sentence-transformers openpyxl joblib
```

### 2. Configure Firebase (Frontend)
The `ui_demo.html` relies on Firebase for authentication.
1. Create a project in [Firebase Console](https://console.firebase.google.com/).
2. Enable **Authentication** (Email/Password).
3. Create user accounts (e.g., `shreya.tech28@gmail.com` as Manager, and `hr@yourcompany.com` for departments).
4. Copy your Web SDK Config from Firebase and paste it into the `firebaseConfig` object inside `ui_demo.html` (Line 150).

### 3. Configure Gmail IMAP (Backend)
The backend (`api_prototype.py`) needs an App Password to read live emails.
1. Go to your Google Account -> Security -> App Passwords.
2. Generate an App Password.
3. Open `api_prototype.py` and paste the password into `MANAGER_PASSWORD`. 
*(Note: Never commit this real password to GitHub!)*

---

## 💻 Running the Application

### Step 1: Start the Agentic AI Backend
Launch the Flask REST API to serve predictions and handle live email fetching:
```bash
python api_prototype.py
```
The server will start on `http://127.0.0.1:5000`.

### Step 2: Open the Dashboard
Double-click `ui_demo.html` to open it in your web browser. 

- **Manager Workflow**: Log in with the manager email (`shreya.tech28@gmail.com`). You will see the live inbox. Click **Run Agentic AI Router** to triage the inbox.
- **Department Workflow**: Log out, then log in with a department email (e.g., `hr@...`). You will see the HR queue populated with the newly routed tickets, sorted by Priority.

---

## 🛡 Future Scalability (ERP Integration)
Modern ERP systems (SAP S/4HANA, Oracle NetSuite) and ITSM platforms (Jira, ServiceNow) support webhooks. Instead of polling IMAP, the ERP can send an asynchronous `POST` request to TicketGenie's `/predict` endpoint to instantly triage tickets the second they are submitted.
