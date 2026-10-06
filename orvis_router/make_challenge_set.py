"""
make_challenge_set.py  --  Hand-written challenge test set for Orvis Router.

These sentences are written by hand (not generated from templates).
They are NEVER used for training or tuning.
Run this script to (re)generate data/challenge_test.csv.
"""

import csv
import os

CHALLENGE_ROWS = [
    # Format: (text, route, knowledge_source, operation, time_dependency, tool_required)

    # GENERAL_QA
    ("what exactly is deep learning", "GENERAL_QA", "NONE", "ANSWER", "STATIC", "LLM"),
    ("could you break down how neural networks function", "GENERAL_QA", "NONE", "ANSWER", "STATIC", "LLM"),
    ("I am curious about quantum entanglement", "GENERAL_QA", "NONE", "ANSWER", "STATIC", "LLM"),
    ("briefly explain what machine learning is", "GENERAL_QA", "NONE", "ANSWER", "STATIC", "LLM"),
    ("what is the difference between supervised and unsupervised learning", "GENERAL_QA", "NONE", "ANSWER", "HISTORICAL", "LLM"),

    # CHAT
    ("hey there", "CHAT", "NONE", "CHAT", "STATIC", "LLM"),
    ("you are quite helpful", "CHAT", "NONE", "CHAT", "STATIC", "LLM"),
    ("I just wanted to say hi", "CHAT", "NONE", "CHAT", "STATIC", "LLM"),
    ("can we have a quick chat", "CHAT", "NONE", "CHAT", "STATIC", "LLM"),

    # RAG
    ("pull up my private notes on machine learning", "RAG", "PRIVATE_DOCUMENT", "RETRIEVE", "STATIC", "VECTOR_DB"),
    ("search my personal knowledge base for notes on python", "RAG", "PRIVATE_DOCUMENT", "RETRIEVE", "STATIC", "VECTOR_DB"),
    ("what do my saved documents say about neural networks", "RAG", "PRIVATE_DOCUMENT", "RETRIEVE", "STATIC", "VECTOR_DB"),
    ("look in my private collection for anything about climate", "RAG", "PRIVATE_DOCUMENT", "RETRIEVE", "STATIC", "VECTOR_DB"),

    # WEB_SEARCH
    ("what are the current bitcoin prices", "WEB_SEARCH", "WEB", "SEARCH", "CURRENT", "WEB_SEARCH"),
    ("find out the latest news about AI", "WEB_SEARCH", "WEB", "SEARCH", "CURRENT", "WEB_SEARCH"),
    ("search online for python tutorials", "WEB_SEARCH", "WEB", "SEARCH", "STATIC", "WEB_SEARCH"),
    ("can you look up todays weather forecast online", "WEB_SEARCH", "WEB", "SEARCH", "CURRENT", "WEB_SEARCH"),
    ("get me information about the stock market from the web", "WEB_SEARCH", "WEB", "SEARCH", "CURRENT", "WEB_SEARCH"),

    # FILE_SEARCH
    ("I need you to find my resume on this computer", "FILE_SEARCH", "LOCAL_FILE", "SEARCH", "STATIC", "FILE_SYSTEM"),
    ("help me track down the project report", "FILE_SEARCH", "LOCAL_FILE", "SEARCH", "STATIC", "FILE_SYSTEM"),
    ("where did I save my machine learning notes", "FILE_SEARCH", "LOCAL_FILE", "SEARCH", "STATIC", "FILE_SYSTEM"),
    ("please find the budget file for me", "FILE_SEARCH", "LOCAL_FILE", "SEARCH", "STATIC", "FILE_SYSTEM"),

    # FILE_CREATE
    ("I want to start a new document called project notes", "FILE_CREATE", "LOCAL_FILE", "CREATE", "STATIC", "FILE_SYSTEM"),
    ("please create a new text file for my ideas", "FILE_CREATE", "LOCAL_FILE", "CREATE", "STATIC", "FILE_SYSTEM"),
    ("make me a new spreadsheet", "FILE_CREATE", "LOCAL_FILE", "CREATE", "STATIC", "FILE_SYSTEM"),

    # FILE_DELETE
    ("go ahead and remove the old backup files", "FILE_DELETE", "LOCAL_FILE", "DELETE", "STATIC", "FILE_SYSTEM"),
    ("I want to permanently erase the temp folder", "FILE_DELETE", "LOCAL_FILE", "DELETE", "STATIC", "FILE_SYSTEM"),
    ("get rid of my old notes file", "FILE_DELETE", "LOCAL_FILE", "DELETE", "STATIC", "FILE_SYSTEM"),

    # OPEN_APP
    ("fire up spotify for me", "OPEN_APP", "SYSTEM", "OPEN", "STATIC", "APP_MANAGER"),
    ("can you get chrome running", "OPEN_APP", "SYSTEM", "OPEN", "STATIC", "APP_MANAGER"),
    ("I need vs code to be opened", "OPEN_APP", "SYSTEM", "OPEN", "STATIC", "APP_MANAGER"),
    ("please start the calculator app", "OPEN_APP", "SYSTEM", "OPEN", "STATIC", "APP_MANAGER"),

    # DEVICE_CONTROL
    ("make the screen brighter please", "DEVICE_CONTROL", "SYSTEM", "CONTROL", "STATIC", "DEVICE_CONTROL"),
    ("lower the volume a bit", "DEVICE_CONTROL", "SYSTEM", "CONTROL", "STATIC", "DEVICE_CONTROL"),
    ("switch on wifi", "DEVICE_CONTROL", "SYSTEM", "CONTROL", "STATIC", "DEVICE_CONTROL"),
    ("please turn off bluetooth", "DEVICE_CONTROL", "SYSTEM", "CONTROL", "STATIC", "DEVICE_CONTROL"),

    # SYSTEM_COMMAND
    ("what processes are currently running on my system", "SYSTEM_COMMAND", "SYSTEM", "EXECUTE", "CURRENT", "OS_COMMAND"),
    ("check how much memory is being used", "SYSTEM_COMMAND", "SYSTEM", "EXECUTE", "CURRENT", "OS_COMMAND"),
    ("show me the current time", "SYSTEM_COMMAND", "SYSTEM", "EXECUTE", "CURRENT", "OS_COMMAND"),
    ("set a reminder for my 3pm meeting", "SYSTEM_COMMAND", "SYSTEM", "CREATE", "SCHEDULED", "OS_COMMAND"),
    ("schedule an alarm for tomorrow morning", "SYSTEM_COMMAND", "SYSTEM", "CREATE", "SCHEDULED", "OS_COMMAND"),

    # UNKNOWN - negations (should map to UNKNOWN due to gating)
    ("do not delete my resume", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
    ("never remove my project files", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
    ("please do not open spotify", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
    ("don't search for anything online", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),

    # UNKNOWN - unsupported
    ("book me a flight to london", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
    ("order a pizza for dinner", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
    ("asdfqwerzxcv", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
    ("hsjakdhsajkdhsakjdh", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
    ("send an email to my boss", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
    ("make a phone call to john", "UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE"),
]


def main():
    out_path = os.path.join("data", "challenge_test.csv")
    os.makedirs("data", exist_ok=True)
    columns = ["text", "route", "knowledge_source", "operation", "time_dependency", "tool_required"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in CHALLENGE_ROWS:
            writer.writerow(row)
    print(f"Written {len(CHALLENGE_ROWS)} challenge rows to {out_path}")


if __name__ == "__main__":
    main()
