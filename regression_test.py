import json
import logging
import re
from app import EnterpriseRAGApp

# Enable INFO logging to see retrieval diagnostics
logging.basicConfig(level=logging.INFO)

def test_regression():
    app = EnterpriseRAGApp()
    app.initialize_system()
    
    with open("audit_log.json", "r") as f:
        log_content = f.read()
    
    # Smarter split: look for common separators or start of new JSON objects
    # First, try splitting by the new separator
    entries_raw = log_content.split("<<<LOG_ENTRY_SEPARATOR>>>")
    if len(entries_raw) <= 1:
        # Fallback to the old one
        entries_raw = log_content.split("---")
    
    entries = []
    for raw in entries_raw:
        raw = raw.strip()
        if not raw: continue
        
        # Try to find a valid JSON object within this chunk
        try:
            # Look for the first { and the last }
            start = raw.find('{')
            end = raw.rfind('}')
            if start != -1 and end != -1:
                json_str = raw[start:end+1]
                entry = json.loads(json_str)
                if "query" in entry:
                    entries.append(entry)
        except:
            continue
            
    print(f"\nFound {len(entries)} valid log entries for regression testing.")
    print("\nStarting Regression Test...")
    print("="*80)
    
    for entry in entries:
        query = entry["query"]
        role_filter = [f for f in entry["retrieval_metadata"]["applied_filters"] if f.startswith("role:")]
        role = role_filter[0].split(":")[1] if role_filter else "employee"
        
        print(f"\n[TESTING] Query: '{query}' | Role: '{role}'")
        
        try:
            new_resp = app.run_query(query, role)
            
            print(f"OLD ANSWER: {entry['answer']}")
            print(f"NEW ANSWER: {new_resp['answer']}")
            print(f"CONFIDENCE: {new_resp['confidence']}")
            
            if entry['answer'] != new_resp['answer']:
                if new_resp['answer'] == "Insufficient information available.":
                    print("❌ REGRESSION: Now says insufficient info.")
                elif entry['answer'] == "Insufficient information available.":
                    print("✅ IMPROVEMENT: Now providing an answer.")
                else:
                    print("⚠️ CHANGE: Answer has changed.")
            else:
                print("✨ CONSISTENT")
        except Exception as e:
            print(f"💥 ERROR: {e}")

if __name__ == "__main__":
    test_regression()
