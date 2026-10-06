"""
generate_dataset.py  --  Synthetic dataset generation for Orvis Router.

Generates train.csv, validation.csv, test.csv from route templates.
Uses template groups: all examples from one template group go to the same split
so the test set contains UNSEEN sentence patterns (paraphrase generalisation test).

Usage:
  python generate_dataset.py [--seed 42] [--out_dir data/] [--train_frac 0.72]
"""

import os
import re
import csv
import random
import argparse
import json
from itertools import product

# ---------------------------------------------------------------------------
# Label contract per route (matches config.json and spec section 4)
# ---------------------------------------------------------------------------
ROUTE_LABELS = {
    "GENERAL_QA":     {"knowledge_source": "NONE",             "operation": "ANSWER",   "time_dependency": "STATIC",    "tool_required": "LLM"},
    "CHAT":           {"knowledge_source": "NONE",             "operation": "CHAT",     "time_dependency": "STATIC",    "tool_required": "LLM"},
    "RAG":            {"knowledge_source": "PRIVATE_DOCUMENT", "operation": "RETRIEVE", "time_dependency": "STATIC",    "tool_required": "VECTOR_DB"},
    "WEB_SEARCH":     {"knowledge_source": "WEB",              "operation": "SEARCH",   "time_dependency": "CURRENT",   "tool_required": "WEB_SEARCH"},
    "WEB_SEARCH_STATIC": {"knowledge_source": "WEB",           "operation": "SEARCH",   "time_dependency": "STATIC",    "tool_required": "WEB_SEARCH"},
    "WEB_SEARCH_HIST":{"knowledge_source": "WEB",              "operation": "SEARCH",   "time_dependency": "HISTORICAL","tool_required": "WEB_SEARCH"},
    "FILE_SEARCH":    {"knowledge_source": "LOCAL_FILE",       "operation": "SEARCH",   "time_dependency": "STATIC",    "tool_required": "FILE_SYSTEM"},
    "FILE_CREATE":    {"knowledge_source": "LOCAL_FILE",       "operation": "CREATE",   "time_dependency": "STATIC",    "tool_required": "FILE_SYSTEM"},
    "FILE_DELETE":    {"knowledge_source": "LOCAL_FILE",       "operation": "DELETE",   "time_dependency": "STATIC",    "tool_required": "FILE_SYSTEM"},
    "OPEN_APP":       {"knowledge_source": "SYSTEM",           "operation": "OPEN",     "time_dependency": "STATIC",    "tool_required": "APP_MANAGER"},
    "OPEN_WEB":       {"knowledge_source": "WEB",              "operation": "OPEN",     "time_dependency": "STATIC",    "tool_required": "BROWSER"},
    "DEVICE_CONTROL": {"knowledge_source": "SYSTEM",           "operation": "CONTROL",  "time_dependency": "STATIC",    "tool_required": "DEVICE_CONTROL"},
    "SYSTEM_COMMAND": {"knowledge_source": "SYSTEM",           "operation": "EXECUTE",  "time_dependency": "STATIC",    "tool_required": "OS_COMMAND"},
    "SYSTEM_COMMAND_SCHED": {"knowledge_source": "SYSTEM",     "operation": "CREATE",   "time_dependency": "SCHEDULED", "tool_required": "OS_COMMAND"},
    "SYSTEM_COMMAND_CURR": {"knowledge_source": "SYSTEM",      "operation": "EXECUTE",  "time_dependency": "CURRENT",   "tool_required": "OS_COMMAND"},
    "CHAT_MEMORY":    {"knowledge_source": "MEMORY",           "operation": "RETRIEVE", "time_dependency": "HISTORICAL","tool_required": "MEMORY"},
    "GENERAL_QA_HIST":{"knowledge_source": "NONE",             "operation": "ANSWER",   "time_dependency": "HISTORICAL","tool_required": "LLM"},
    "UNKNOWN":        {"knowledge_source": "NONE",             "operation": "NONE",     "time_dependency": "UNKNOWN",   "tool_required": "NONE"},
}

# Canonical route name for each internal key
CANONICAL_ROUTE = {
    "GENERAL_QA": "GENERAL_QA",
    "GENERAL_QA_HIST": "GENERAL_QA",
    "CHAT": "CHAT",
    "CHAT_MEMORY": "CHAT",
    "RAG": "RAG",
    "WEB_SEARCH": "WEB_SEARCH",
    "WEB_SEARCH_STATIC": "WEB_SEARCH",
    "WEB_SEARCH_HIST": "WEB_SEARCH",
    "FILE_SEARCH": "FILE_SEARCH",
    "FILE_CREATE": "FILE_CREATE",
    "FILE_DELETE": "FILE_DELETE",
    "OPEN_APP": "OPEN_APP",
    "OPEN_WEB": "OPEN_APP",
    "DEVICE_CONTROL": "DEVICE_CONTROL",
    "SYSTEM_COMMAND": "SYSTEM_COMMAND",
    "SYSTEM_COMMAND_SCHED": "SYSTEM_COMMAND",
    "SYSTEM_COMMAND_CURR": "SYSTEM_COMMAND",
    "UNKNOWN": "UNKNOWN",
}

# ---------------------------------------------------------------------------
# Template groups (each group -> one split; unseen groups in test)
# ---------------------------------------------------------------------------
# Format: list of (route_key, template_string) pairs
# Slots in templates: {topic}, {file}, {app}, {device}, {query}

FILE_SLOTS = ["my notes", "my resume", "the project report", "the budget spreadsheet",
              "my todo list", "the contract", "my research notes", "the meeting minutes",
              "my diary", "the lecture notes", "my journal", "the invoice",
              "my shopping list", "the presentation", "my code file"]

APP_SLOTS = ["Spotify", "Chrome", "Firefox", "VLC", "Notepad", "VS Code",
             "the calculator", "the calendar", "Slack", "Discord", "Zoom",
             "the browser", "Word", "Excel", "the terminal"]

DEVICE_SLOTS = ["the volume", "the brightness", "wifi", "bluetooth", "the screen",
                "the microphone", "the webcam", "night mode", "airplane mode", "the speakers"]

TOPIC_SLOTS = ["machine learning", "quantum computing", "climate change",
               "Python programming", "the French Revolution", "deep learning",
               "the Roman Empire", "artificial intelligence", "black holes",
               "the stock market", "evolution", "cryptography", "neuroscience",
               "world war 2", "renewable energy"]

QUERY_SLOTS = ["latest news", "current events", "recent developments",
               "today's headlines", "breaking news", "live scores",
               "current bitcoin price", "today's weather", "current exchange rate",
               "the latest research", "recent updates", "today's news"]

TEMPLATE_GROUPS = [
    # ------- GENERAL_QA -------
    ("GENERAL_QA",    "what is {topic}"),
    ("GENERAL_QA",    "explain {topic} to me"),
    ("GENERAL_QA",    "how does {topic} work"),
    ("GENERAL_QA",    "tell me about {topic}"),
    ("GENERAL_QA",    "can you explain {topic}"),
    ("GENERAL_QA",    "give me an overview of {topic}"),
    ("GENERAL_QA",    "I want to understand {topic}"),
    ("GENERAL_QA",    "describe {topic} in simple terms"),
    ("GENERAL_QA_HIST", "what happened with {topic} in history"),
    ("GENERAL_QA_HIST", "historically speaking what is {topic}"),
    ("GENERAL_QA_HIST", "what were the origins of {topic}"),
    ("GENERAL_QA_HIST", "when did {topic} start"),

    # ------- CHAT -------
    ("CHAT", "hello"),
    ("CHAT", "hi how are you"),
    ("CHAT", "good morning"),
    ("CHAT", "thanks for the help"),
    ("CHAT", "that was helpful thank you"),
    ("CHAT", "what can you do"),
    ("CHAT", "I need some help"),
    ("CHAT", "nice to meet you"),
    ("CHAT", "how is your day going"),
    ("CHAT", "tell me a joke"),
    ("CHAT", "what do you think about that"),
    ("CHAT", "let us chat for a while"),
    ("CHAT_MEMORY", "what did I ask you earlier"),
    ("CHAT_MEMORY", "do you remember what we talked about"),
    ("CHAT_MEMORY", "what was my last question"),
    ("CHAT_MEMORY", "recall our previous conversation"),
    ("CHAT_MEMORY", "what did I tell you before"),

    # ------- RAG -------
    ("RAG", "find my private notes about {topic}"),
    ("RAG", "search my knowledge base for {topic}"),
    ("RAG", "look up {topic} in my private documents"),
    ("RAG", "what does my knowledge base say about {topic}"),
    ("RAG", "search my vector database for {topic}"),
    ("RAG", "find information about {topic} in my documents"),
    ("RAG", "query my private knowledge base for {topic}"),
    ("RAG", "retrieve {topic} from my private collection"),
    ("RAG", "look for {topic} in my personal knowledge base"),
    ("RAG", "get me the document about {topic} from my database"),

    # ------- WEB_SEARCH -------
    ("WEB_SEARCH", "search the internet for {query}"),
    ("WEB_SEARCH", "look up {query} online"),
    ("WEB_SEARCH", "google {query}"),
    ("WEB_SEARCH", "search online for {query}"),
    ("WEB_SEARCH", "find {query} on the web"),
    ("WEB_SEARCH", "what is {query}"),
    ("WEB_SEARCH", "show me {query} from the internet"),
    ("WEB_SEARCH", "browse the web for {query}"),
    ("WEB_SEARCH_STATIC", "search the web for {topic}"),
    ("WEB_SEARCH_STATIC", "look up {topic} on the internet"),
    ("WEB_SEARCH_STATIC", "find information about {topic} online"),
    ("WEB_SEARCH_STATIC", "search online for information about {topic}"),
    ("WEB_SEARCH_HIST", "search the internet for history of {topic}"),
    ("WEB_SEARCH_HIST", "look up historical information about {topic} online"),

    # ------- FILE_SEARCH -------
    ("FILE_SEARCH", "find {file}"),
    ("FILE_SEARCH", "search for {file} on my computer"),
    ("FILE_SEARCH", "locate {file}"),
    ("FILE_SEARCH", "where is {file}"),
    ("FILE_SEARCH", "find {file} on my laptop"),
    ("FILE_SEARCH", "look for {file} in my files"),
    ("FILE_SEARCH", "search my files for {file}"),
    ("FILE_SEARCH", "help me find {file}"),
    ("FILE_SEARCH", "can you find {file}"),
    ("FILE_SEARCH", "show me {file}"),

    # ------- FILE_CREATE -------
    ("FILE_CREATE", "create {file}"),
    ("FILE_CREATE", "make {file}"),
    ("FILE_CREATE", "create a new file called {file}"),
    ("FILE_CREATE", "write {file}"),
    ("FILE_CREATE", "start a new document called {file}"),
    ("FILE_CREATE", "make a new file named {file}"),
    ("FILE_CREATE", "I need to create {file}"),
    ("FILE_CREATE", "please create {file} for me"),
    ("FILE_CREATE", "save a new file as {file}"),
    ("FILE_CREATE", "generate {file}"),

    # ------- FILE_DELETE -------
    ("FILE_DELETE", "delete {file}"),
    ("FILE_DELETE", "remove {file}"),
    ("FILE_DELETE", "erase {file}"),
    ("FILE_DELETE", "get rid of {file}"),
    ("FILE_DELETE", "trash {file}"),
    ("FILE_DELETE", "I want to delete {file}"),
    ("FILE_DELETE", "please remove {file}"),
    ("FILE_DELETE", "permanently delete {file}"),

    # ------- OPEN_APP -------
    ("OPEN_APP", "open {app}"),
    ("OPEN_APP", "launch {app}"),
    ("OPEN_APP", "start {app}"),
    ("OPEN_APP", "run {app}"),
    ("OPEN_APP", "open up {app}"),
    ("OPEN_APP", "can you open {app}"),
    ("OPEN_APP", "please launch {app}"),
    ("OPEN_APP", "I need {app} open"),
    ("OPEN_WEB", "open {app} in the browser"),
    ("OPEN_WEB", "go to {app} website"),
    ("OPEN_WEB", "navigate to {app}"),

    # ------- DEVICE_CONTROL -------
    ("DEVICE_CONTROL", "turn up {device}"),
    ("DEVICE_CONTROL", "turn down {device}"),
    ("DEVICE_CONTROL", "increase {device}"),
    ("DEVICE_CONTROL", "decrease {device}"),
    ("DEVICE_CONTROL", "turn on {device}"),
    ("DEVICE_CONTROL", "turn off {device}"),
    ("DEVICE_CONTROL", "enable {device}"),
    ("DEVICE_CONTROL", "disable {device}"),
    ("DEVICE_CONTROL", "set {device} to maximum"),
    ("DEVICE_CONTROL", "toggle {device}"),
    ("DEVICE_CONTROL", "switch on {device}"),
    ("DEVICE_CONTROL", "mute {device}"),

    # ------- SYSTEM_COMMAND -------
    ("SYSTEM_COMMAND", "run a system command"),
    ("SYSTEM_COMMAND", "execute a shell command"),
    ("SYSTEM_COMMAND", "show me the running processes"),
    ("SYSTEM_COMMAND", "list all running processes"),
    ("SYSTEM_COMMAND", "check system status"),
    ("SYSTEM_COMMAND", "show disk usage"),
    ("SYSTEM_COMMAND", "check memory usage"),
    ("SYSTEM_COMMAND", "show cpu usage"),
    ("SYSTEM_COMMAND", "what time is it"),
    ("SYSTEM_COMMAND", "what is the current time"),
    ("SYSTEM_COMMAND_CURR", "what is the date today"),
    ("SYSTEM_COMMAND_CURR", "show me today's date"),
    ("SYSTEM_COMMAND_SCHED", "set a reminder for {topic}"),
    ("SYSTEM_COMMAND_SCHED", "schedule an alarm for {topic}"),
    ("SYSTEM_COMMAND_SCHED", "remind me about {topic}"),
    ("SYSTEM_COMMAND_SCHED", "set a timer for {topic}"),
    ("SYSTEM_COMMAND_SCHED", "create a scheduled task for {topic}"),

    # ------- UNKNOWN -------
    ("UNKNOWN", "do not delete {file}"),
    ("UNKNOWN", "never delete {file}"),
    ("UNKNOWN", "please do not remove {file}"),
    ("UNKNOWN", "do not open {app}"),
    ("UNKNOWN", "book a flight to Paris"),
    ("UNKNOWN", "order pizza for me"),
    ("UNKNOWN", "buy me coffee"),
    ("UNKNOWN", "asdfghjkl"),
    ("UNKNOWN", "xkdj fjdks opqr"),
    ("UNKNOWN", "zxywvut"),
    ("UNKNOWN", "do not search for {topic}"),
    ("UNKNOWN", "never search my files for {file}"),
    ("UNKNOWN", "can you do nothing"),
    ("UNKNOWN", ""),  # empty query
    ("UNKNOWN", "123 456 789"),
    ("UNKNOWN", "hmm"),
    ("UNKNOWN", "blah blah blah"),
]


def fill_template(template: str, rng: random.Random) -> str:
    """Fill all slots in a template with randomly chosen values."""
    SLOTS = {
        "topic": TOPIC_SLOTS,
        "file": FILE_SLOTS,
        "app": APP_SLOTS,
        "device": DEVICE_SLOTS,
        "query": QUERY_SLOTS,
    }
    result = template
    for slot, values in SLOTS.items():
        if "{" + slot + "}" in result:
            result = result.replace("{" + slot + "}", rng.choice(values))
    return result


def generate_examples(n_per_template: int = 8, seed: int = 42) -> list[dict]:
    """
    Generate examples from all templates.
    Each (route_key, template) pair produces n_per_template examples
    with different slot values.
    """
    rng = random.Random(seed)
    rows = []

    for route_key, template in TEMPLATE_GROUPS:
        if not template:  # empty template -> UNKNOWN with empty text
            text = ""
        else:
            seen = set()
            for _ in range(n_per_template * 3):  # try 3x to get unique
                t = fill_template(template, rng)
                if t not in seen:
                    seen.add(t)
                    if len(seen) >= n_per_template:
                        break
            for t in seen:
                labels = ROUTE_LABELS[route_key]
                rows.append({
                    "text": t,
                    "route": CANONICAL_ROUTE[route_key],
                    "knowledge_source": labels["knowledge_source"],
                    "operation": labels["operation"],
                    "time_dependency": labels["time_dependency"],
                    "tool_required": labels["tool_required"],
                    "_template_group": f"{route_key}::{template}",
                })
            continue

        labels = ROUTE_LABELS[route_key]
        rows.append({
            "text": text,
            "route": CANONICAL_ROUTE[route_key],
            "knowledge_source": labels["knowledge_source"],
            "operation": labels["operation"],
            "time_dependency": labels["time_dependency"],
            "tool_required": labels["tool_required"],
            "_template_group": f"{route_key}::empty",
        })

    return rows


def template_grouped_split(rows: list[dict], train_frac: float = 0.72,
                            val_frac: float = 0.14, seed: int = 42):
    """
    Split by template group so all examples from one template go to one split.
    This ensures the test set has UNSEEN sentence patterns.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[row["_template_group"]].append(row)

    group_keys = sorted(groups.keys())  # deterministic order
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n = len(group_keys)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_keys = set(group_keys[:n_train])
    val_keys = set(group_keys[n_train: n_train + n_val])
    test_keys = set(group_keys[n_train + n_val:])

    train, val, test = [], [], []
    for key in group_keys:
        rows_g = groups[key]
        if key in train_keys:
            train.extend(rows_g)
        elif key in val_keys:
            val.extend(rows_g)
        else:
            test.extend(rows_g)

    return train, val, test


def write_csv(rows: list[dict], path: str):
    COLUMNS = ["text", "route", "knowledge_source", "operation", "time_dependency", "tool_required"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row[c] for c in COLUMNS})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default="data")
    p.add_argument("--n_per_template", type=int, default=8)
    p.add_argument("--train_frac", type=float, default=0.72)
    p.add_argument("--val_frac", type=float, default=0.14)
    args = p.parse_args()

    print(f"Generating dataset (seed={args.seed}, n_per_template={args.n_per_template})")
    rows = generate_examples(n_per_template=args.n_per_template, seed=args.seed)
    print(f"  Total examples: {len(rows)}")

    train, val, test = template_grouped_split(
        rows, train_frac=args.train_frac, val_frac=args.val_frac, seed=args.seed
    )

    os.makedirs(args.out_dir, exist_ok=True)
    write_csv(train, os.path.join(args.out_dir, "train.csv"))
    write_csv(val, os.path.join(args.out_dir, "validation.csv"))
    write_csv(test, os.path.join(args.out_dir, "test.csv"))

    print(f"  train={len(train)}  val={len(val)}  test={len(test)}")
    print(f"  Written to {args.out_dir}/")


if __name__ == "__main__":
    main()
