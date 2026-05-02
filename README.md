# TicketGenie – Agentic AI Ticket Router

## Overview

TicketGenie is an Agentic AI prototype designed to automatically read, classify, and autonomously route internal support and QA tickets without human intervention. By acting as an intelligent agent leveraging Machine Learning (ML) and Natural Language Processing (NLP), TicketGenie monitors inboxes, reduces manual triage effort, ensures consistent ticket categorization, and drastically accelerates response times.

This project was built to address the bottleneck of manually reading and assigning support tickets in an ERP ecosystem.

## Key Features

1. **Automatic Classification**: Predicts the exact module/issue category (e.g., PO, Payroll, FA) based on the raw ticket description.
2. **Smart Prioritization**: Automatically flags tickets as `Urgent`, `High`, `Medium`, or `Low` based on critical keyword detection (e.g., "system down", "completely broken").
3. **Automated Agentic Routing**: Instantly suggests and acts to forward the email to the appropriate support or QA team (e.g., Procurement Team, IT Web Services) using a predefined routing logic map.
4. **Data Anonymization**: Cleanses raw data by masking sensitive customer names to protect PII (Personally Identifiable Information).
5. **REST API**: Fully functional Flask API for easy integration into existing ticketing systems.
6. **Modern Demo UI**: A responsive, interactive web interface to test ticket classification in real-time.

---

## Project Structure

| File | Purpose |
|------|---------|
| `baseline_pipeline.py` | Data anonymization, preprocessing, and training of the TF-IDF + Logistic Regression baseline model. |
| `enhanced_pipeline.py` | Advanced pipeline that uses Sentence-Transformer embeddings and combines statistical models with rule-based LLM-style logic for higher accuracy. |
| `api_prototype.py` | Flask REST API that loads the trained model and provides endpoints for ticket classification and routing. |
| `ui_demo.html` | Beautiful, interactive web interface with a **secure login portal** to test and demonstrate the classification pipeline visually. |
| `email_router.py` | Standalone script that connects to a Manager's inbox (via IMAP), classifies unread tickets, and forwards them to departmental emails (via SMTP). |
| `test_new_tickets.py` | Automated testing script that generates and classifies 25 synthetic unseen tickets to validate the model's real-world performance. |
| `utilities.py` | Shared utility functions (text preprocessing, priority logic, routing map). |
| `given.xlsx` | The original raw ticket dataset. |
| `Labeled_Pilot_Dataset.xlsx` | The cleaned, anonymized, and automatically labeled output dataset. |

---

## Quick Start Guide

### 1. Install Dependencies

Ensure you have Python 3.8+ installed. Then install the required libraries:

```bash
pip install pandas numpy scikit-learn openpyxl flask flask-cors sentence-transformers joblib
```

### 2. Train the Models

First, run the baseline pipeline to generate the anonymized dataset and the foundational TF-IDF model:

```bash
python baseline_pipeline.py
```
*(This creates `baseline_model.pkl`, `Labeled_Pilot_Dataset.xlsx`, and `baseline_accuracy_report.txt`)*

If you want to experiment with the advanced embeddings model, run:

```bash
python enhanced_pipeline.py
```
*(This generates `enhanced_model.pkl` and `comparison_report.txt`)*

### 3. Start the API Server

Launch the REST API to serve predictions:

```bash
python api_prototype.py
```
The server will start on `http://127.0.0.1:5000`.

### 4. Run the Demo UI

Double-click `ui_demo.html` to open it in your web browser. 
You will be greeted by a **secure login portal** (use `admin` / `admin` to log in). Once authenticated, you can type in support tickets or load pre-made samples, and see the model classify and route them in real-time.

### 5. Test Email Routing
If you want to test the automated email router that fetches tickets from a manager's inbox and forwards them:
```bash
python email_router.py
```
*(By default, this runs in `mock_mode`. To use it in production, open the file and replace `IMAP_SERVER`, `SMTP_SERVER`, and `MANAGER_EMAIL` with real company credentials).*

---

## Future Scalability & ERP Integration (e.g., SAP, Oracle)

TicketGenie is designed as a modular prototype that can scale into enterprise production environments.

### 1. Integration via REST API
Modern ERP systems (SAP S/4HANA, Oracle NetSuite) and ITSM platforms (Jira, ServiceNow, Zendesk) support webhooks and REST APIs.
* **Workflow**: When a user submits a ticket in the ERP, the system sends an asynchronous `POST` request to TicketGenie's `/predict` endpoint. TicketGenie responds with the predicted module and team, and the ERP automatically assigns the ticket queue.

### 2. Transitioning to Deep Learning (LLMs)
While the current system uses TF-IDF and lightweight Sentence Transformers (MiniLM) for high speed and low compute requirements, a production system could integrate Large Language Models (like Llama-3 or GPT-4) or fine-tuned BERT models for complex, multi-paragraph ticket comprehension.

### 3. Continuous Learning
To prevent the model from becoming outdated as new ERP modules are released:
* Implement a **feedback loop**: When a human agent corrects an improperly routed ticket, save the correction to a database.
* Schedule weekly retraining pipelines (`cron` or Airflow) to re-train the models on the newly validated data, continuously increasing accuracy.

### 4. Multi-lingual Support
For global ERP deployments, the text preprocessor can be upgraded to detect language and either translate tickets to English before classification or use multi-lingual embeddings (e.g., `paraphrase-multilingual-MiniLM-L12-v2`).
