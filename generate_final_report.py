 
import json
import requests
from pathlib import Path
 
# -------------------------------
# Configuration
# -------------------------------
 
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3:latest"
 
RESULTS_FILE = Path("reports/results.json")
REPORT_FILE = Path("reports/Final_AI_QA_Report.md")
 
 
def generate_report():
 
    print("\nReading Pytest results...")
 
    if not RESULTS_FILE.exists():
        print("ERROR: results.json not found.")
        print("Run pytest first to generate the JSON report.")
        return
 
    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        results = json.load(file)
 
    # Extract only important test information
    summary = results.get("summary", {})
    tests = results.get("tests", [])
 
    compact_results = {
        "summary": summary,
        "tests": [
            {
                "nodeid": test.get("nodeid"),
                "outcome": test.get("outcome"),
                "duration": test.get("duration"),
                "call": test.get("call", {})
            }
            for test in tests
        ]
    }
 
    print("Preparing AI report...")
 
    prompt = f"""
    You are a Senior QA Engineer.
 
    Analyze these Pytest execution results:
 
    {json.dumps(compact_results, indent=2)[:12000]}
 
    Generate a concise Markdown QA report with:
 
    1. Test execution summary
    2. Passed tests
    3. Failed tests
    4. Important failure details
    5. Recommendations
 
    IMPORTANT:
    - Do not invent test results.
    - Use only the supplied data.
    - If information is missing, mention that it is unavailable.
    - Keep the report concise.
    """
 
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 700
        }
    }
 
    try:
        print("Sending results to Ollama...")
        print("Please wait while Llama 3 generates the report.")
 
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=(10, 600)
        )
 
        response.raise_for_status()
 
        report = response.json()["message"]["content"]
 
        REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
        REPORT_FILE.write_text(report, encoding="utf-8")
 
        print("\nAI QA report generated successfully!")
        print(f"Report location: {REPORT_FILE}")
 
    except requests.exceptions.Timeout:
        print("\nERROR: Ollama took longer than 10 minutes.")
        print("Try a smaller model or reduce the input results.")
 
    except requests.exceptions.ConnectionError:
        print("\nERROR: Cannot connect to Ollama.")
        print("Check whether Ollama is running.")
 
    except requests.exceptions.RequestException as error:
        print(f"\nERROR communicating with Ollama: {error}")
 
 
if __name__ == "__main__":
    generate_report()