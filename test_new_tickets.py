"""
test_new_tickets.py -- Test the trained baseline model on fresh unseen tickets.

Generates 25 synthetic tickets that mimic real-world ERP support requests,
classifies them using the saved baseline model, assigns priority, suggests
routing, and writes results to test_results.json + console table.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import json
import joblib
from utilities import preprocess_text, determine_priority, suggest_routing

# ── 25 synthetic test tickets ──────────────────────────────────────────────
TEST_TICKETS = [
    "PO approval is stuck in pending for the last 3 days",
    "Payroll salary calculation shows wrong overtime amount",
    "QC inspection report not generating for batch #4421",
    "Web Approval screen is blank after login",
    "Inventory stock count mismatch between system and warehouse",
    "FA module - journal entry posting gives error 500",
    "Sales return is not working for Paper Division 04",
    "MIS daily report columns are misaligned in PDF export",
    "System is completely down, nobody can access ERP",
    "E-Invoice generation failing with GST portal timeout",
    "Raw material inspection pending list not showing new entries",
    "Scrap sales voucher amount does not match ledger total",
    "Employee master export to Excel is missing phone numbers",
    "Auto PO creation not picking correct supplier from ASL",
    "Crystal report print options missing in new EXE update",
    "User rights screen does not save changes after clicking apply",
    "Power consumption report shows negative values for Unit 3",
    "HT Sales invoice number sequence has a gap",
    "Canteen meal deduction not reflecting in payslip",
    "SPG production log entry form is very slow to load",
    "MMS maintenance schedule alert emails not being sent",
    "Depot sales order status stuck at 'Processing'",
    "Domestic sales tax calculation wrong for interstate orders",
    "Weaving yarn inventory shows duplicate item codes",
    "Purchase order amendment history not visible to approver",
]

MODEL_PATH = "baseline_model.pkl"


def main():
    # Load trained model
    print("\nLoading trained model ...")
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        print(f"[ERROR] Model file '{MODEL_PATH}' not found. Run baseline_pipeline.py first.")
        return

    print(f"Classifying {len(TEST_TICKETS)} unseen tickets ...\n")

    results = []
    header = f"{'#':>3}  {'Predicted Module':<18}  {'Priority':<8}  {'Routing':<35}  Description"
    print(header)
    print("-" * len(header) + "-" * 40)

    for i, raw_text in enumerate(TEST_TICKETS, start=1):
        cleaned = preprocess_text(raw_text)
        predicted_module = model.predict([cleaned])[0]
        priority = determine_priority(raw_text)
        routing = suggest_routing(predicted_module)

        result = {
            "ticket_id": f"TEST-{i:03d}",
            "input_text": raw_text,
            "cleaned_text": cleaned,
            "predicted_module": predicted_module,
            "priority": priority,
            "routing_suggestion": routing,
        }
        results.append(result)

        # Truncate description for table display
        short_desc = raw_text[:55] + ("..." if len(raw_text) > 55 else "")
        print(f"{i:>3}  {predicted_module:<18}  {priority:<8}  {routing:<35}  {short_desc}")

    # Save to JSON
    output_file = "test_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Results saved to {output_file}")
    print(f"     Total tickets tested: {len(results)}\n")


if __name__ == "__main__":
    main()
