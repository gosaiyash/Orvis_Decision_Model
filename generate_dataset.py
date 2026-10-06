"""
generate_dataset.py  -  Orvis Router dataset generator
=======================================================
Creates data/router_dataset.csv (+ train/validation/test splits) from
HAND-WRITTEN template groups. Nothing is random-word-swapped: every template
is a real sentence pattern, every slot list holds values that make sense there.

KEY IDEA - "template-grouped split"
-----------------------------------
Every template (e.g. "where is my {fnoun}") is one *unit*. All sentences made
from one template go to the SAME split. So the test set contains sentence
*patterns* the model never saw while training -> it measures paraphrase
generalisation, not memorisation.

Usage:
    python generate_dataset.py                      # defaults
    python generate_dataset.py --seed 7 --per-route 300 --per-template 10

Edit the TEMPLATE GROUPS section to add your own phrasing - it is plain Python.
"""
import argparse
import csv
import os
import random
import re
from collections import defaultdict, Counter

HEADS = ["route", "knowledge_source", "operation", "time_dependency", "tool_required"]


def L(route, ks, op, t, tool):
    return dict(route=route, knowledge_source=ks, operation=op,
                time_dependency=t, tool_required=tool)


# ----------------------------------------------------------------------------
# LABEL BUNDLES (the "contract" between routes and the other 4 heads)
# ----------------------------------------------------------------------------
QA_S = L("GENERAL_QA", "NONE", "ANSWER", "STATIC", "LLM")
QA_H = L("GENERAL_QA", "NONE", "ANSWER", "HISTORICAL", "LLM")
CHAT = L("CHAT", "NONE", "CHAT", "STATIC", "LLM")
MEM_GET = L("CHAT", "MEMORY", "RETRIEVE", "HISTORICAL", "MEMORY")
MEM_SET = L("CHAT", "MEMORY", "UPDATE", "STATIC", "MEMORY")
RAG_P = L("RAG", "PRIVATE_DOCUMENT", "RETRIEVE", "STATIC", "VECTOR_DB")
RAG_V = L("RAG", "VECTOR_DB", "RETRIEVE", "STATIC", "VECTOR_DB")
WEB_C = L("WEB_SEARCH", "WEB", "SEARCH", "CURRENT", "WEB_SEARCH")
WEB_S = L("WEB_SEARCH", "WEB", "SEARCH", "STATIC", "WEB_SEARCH")
WEB_H = L("WEB_SEARCH", "WEB", "SEARCH", "HISTORICAL", "WEB_SEARCH")
FS_S = L("FILE_SEARCH", "LOCAL_FILE", "SEARCH", "STATIC", "FILE_SYSTEM")
FS_H = L("FILE_SEARCH", "LOCAL_FILE", "SEARCH", "HISTORICAL", "FILE_SYSTEM")
FC = L("FILE_CREATE", "LOCAL_FILE", "CREATE", "STATIC", "FILE_SYSTEM")
FU = L("FILE_CREATE", "LOCAL_FILE", "UPDATE", "STATIC", "FILE_SYSTEM")
FD = L("FILE_DELETE", "LOCAL_FILE", "DELETE", "STATIC", "FILE_SYSTEM")
APP_OPEN = L("OPEN_APP", "SYSTEM", "OPEN", "STATIC", "APP_MANAGER")
APP_CTRL = L("OPEN_APP", "SYSTEM", "CONTROL", "STATIC", "APP_MANAGER")
SITE = L("OPEN_APP", "WEB", "OPEN", "STATIC", "BROWSER")
DEV = L("DEVICE_CONTROL", "SYSTEM", "CONTROL", "STATIC", "DEVICE_CONTROL")
SYS_X = L("SYSTEM_COMMAND", "SYSTEM", "EXECUTE", "STATIC", "OS_COMMAND")
SYS_CUR = L("SYSTEM_COMMAND", "SYSTEM", "EXECUTE", "CURRENT", "OS_COMMAND")
SYS_SCH = L("SYSTEM_COMMAND", "SYSTEM", "EXECUTE", "SCHEDULED", "OS_COMMAND")
REMIND = L("SYSTEM_COMMAND", "SYSTEM", "CREATE", "SCHEDULED", "OS_COMMAND")
UNK = L("UNKNOWN", "NONE", "NONE", "UNKNOWN", "NONE")

# ----------------------------------------------------------------------------
# SLOT VALUES  (every list must read naturally inside the templates using it)
# ----------------------------------------------------------------------------
SLOTS = {
    "topic": ["machine learning", "neural networks", "operating systems", "data structures",
              "photosynthesis", "inflation", "recursion", "blockchain", "the water cycle",
              "gradient descent", "tcp ip", "black holes", "git branching", "sql joins",
              "compound interest", "deadlock", "normalization in databases",
              "object oriented programming", "cloud computing", "the solar system",
              "supply and demand", "binary search", "overfitting", "climate change",
              "quantum computing", "encryption", "the internet", "vaccines", "democracy"],
    "pair": ["tcp and udp", "a list and a tuple", "ram and rom", "a stack and a queue",
             "ai and machine learning", "a virus and a bacteria", "sql and nosql",
             "a process and a thread", "a compiler and an interpreter", "weather and climate",
             "stocks and bonds", "an array and a linked list"],
    "hist": ["the french revolution", "world war two", "the indian independence movement",
             "the moon landing", "the fall of the berlin wall", "the 2008 financial crisis",
             "the industrial revolution", "the partition of india", "the cold war"],
    "year": ["1947", "1969", "1991", "2001", "2008", "2014", "2020", "1857", "1999", "2016"],
    "evyear": ["the cricket world cup in 2011", "the football world cup in 2014",
               "the nobel peace prize in 2014", "the olympics in 2012",
               "the cricket world cup in 2003", "the football world cup in 2010"],
    "person": ["mahatma gandhi", "isaac newton", "apj abdul kalam", "albert einstein",
               "napoleon", "marie curie", "alan turing", "ada lovelace"],
    "codetask": ["reverse a string", "check if a number is prime", "sort a list",
                 "find the factorial of a number", "read a csv file", "merge two dictionaries",
                 "count the words in a sentence", "find the largest number in a list"],
    "lang": ["python", "java", "c plus plus", "javascript"],
    "math": ["25 times 16", "15 percent of 2400", "the square root of 144", "18 divided by 4",
             "340 plus 275", "2 to the power 10", "12 percent of 850", "99 minus 47"],
    "unit": ["5 km to miles", "70 kg to pounds", "36 celsius to fahrenheit", "10 inches to cm",
             "3 liters to millilitres", "100 miles to km"],
    "phr": ["good morning", "thank you very much", "where is the station", "how are you",
            "i am hungry", "see you tomorrow"],
    "tolang": ["hindi", "gujarati", "french", "spanish", "german"],
    "fnoun": ["invoice", "resume", "assignment", "project report", "marksheet", "lecture notes",
              "bank statement", "electricity bill", "presentation", "thesis draft",
              "photos from the trip", "python project", "budget sheet", "offer letter",
              "college timetable"],
    "ftype": ["pdf", "word", "excel", "powerpoint", "text", "image", "video", "python",
              "csv", "zip", "mp3"],
    "loc": ["on the desktop", "in the documents folder", "in the downloads folder",
            "on the d drive", "on the e drive", "in the pictures folder",
            "in my projects folder", "on the c drive"],
    "fname": ["notes.txt", "report.docx", "budget.xlsx", "todo.txt", "main.py", "readme.md",
              "data.csv", "summary.pdf", "ideas.txt", "draft.docx"],
    "fname2": ["notes_old.txt", "final_report.docx", "budget_2026.xlsx", "tasks.txt", "app.py",
               "info.md", "dataset.csv", "summary_v2.pdf", "plan.txt", "letter.docx"],
    "folder": ["college", "project backup", "invoices 2026", "study material",
               "python practice", "trip photos", "orvis data", "assignments", "music", "temp"],
    "content": ["buy milk", "meeting at 5", "finish the assignment", "call the bank",
                "revise chapter 4", "pay the rent"],
    "app": ["chrome", "firefox", "edge", "notepad", "calculator", "vs code", "spotify",
            "whatsapp", "microsoft word", "excel", "powerpoint", "file explorer",
            "task manager", "command prompt", "paint", "vlc", "telegram", "pycharm",
            "outlook", "zoom", "settings", "camera", "terminal", "teams"],
    "appb": ["chrome browser", "firefox browser", "edge browser"],
    "site": ["youtube", "gmail", "github", "stackoverflow", "wikipedia", "amazon", "flipkart",
             "netflix", "linkedin", "google maps", "instagram"],
    "pct": ["10", "20", "25", "30", "40", "50", "60", "70", "75", "80", "90", "100"],
    "radio": ["wifi", "bluetooth", "mobile hotspot", "airplane mode"],
    "mode": ["night light", "dark mode", "battery saver", "do not disturb", "focus assist"],
    "audio": ["speakers", "microphone", "sound"],
    "sched": ["in 30 minutes", "after 1 hour", "at 11 pm", "in 10 minutes", "at midnight",
              "in two hours"],
    "rem": ["to drink water", "to submit the assignment", "about the meeting",
            "to call my mother", "to take a break", "to pay the electricity bill",
            "to charge my laptop"],
    "when": ["tomorrow at 5 pm", "tonight at 9", "in 30 minutes", "on monday morning",
             "next friday at 10 am", "at 6:30 am", "in two hours", "every day at 8 am"],
    "clock": ["6 am", "7:30 am", "5 in the morning", "4:45 pm", "6:15 am", "9 pm"],
    "mins": ["5", "10", "15", "20", "45"],
    "drive": ["c drive", "d drive", "e drive"],
    "cmd": ["ipconfig", "dir", "ping google.com", "systeminfo", "tasklist"],
    "memfact": ["my birthday is in march", "i like black coffee", "my exam is next week",
                "my favorite color is blue", "i prefer dark mode", "my sister lives in pune",
                "i study at lj university"],
    "doc": ["lecture notes", "uploaded pdf", "study material", "project report", "notes",
            "documents", "textbook pdf", "research papers"],
    "webcur": ["today's weather in ahmedabad", "the latest cricket score", "current petrol price in gujarat",
               "bitcoin price right now", "gold rate today", "the latest tech news",
               "the ipl points table", "the latest python version", "today's top headlines",
               "the dollar to rupee rate today", "sensex today", "the latest iphone price in india",
               "movies releasing this week", "weather tomorrow in surat", "current time in new york",
               "the time in tokyo right now", "latest news about isro", "today's match schedule",
               "the nifty value now", "news about the election results"],
    "webstat": ["python tutorials for beginners", "best laptops under 50000", "paneer butter masala recipes",
                "how to tie a tie", "tourist places in goa", "online courses for machine learning",
                "reviews of the nothing phone", "free resume templates", "how to learn docker",
                "good books on statistics", "cheap flights guide for students",
                "yoga exercises for back pain"],
    "webhist": ["the 2011 cricket world cup final", "the 2008 financial crisis",
                "the history of the internet", "what happened in 2020",
                "the 1999 kargil war", "the first moon landing"],
}


def chunk_slot(name, items, n):
    """Spread a list of free-standing utterances over n pseudo-templates so that
    the template-grouped split can put DIFFERENT utterances in train/val/test."""
    items = list(items)
    size = max(1, len(items) // n)
    out = []
    for i in range(n):
        part = items[i * size:(i + 1) * size] if i < n - 1 else items[i * size:]
        if not part:
            continue
        SLOTS[f"{name}{i}"] = part
        out.append("{" + f"{name}{i}" + "}")
    return out


# ----------------------------------------------------------------------------
# TEMPLATE GROUPS  (label, kind, [templates])
#   kind: "cmd" -> imperative, gets polite prefixes/suffixes ("please", "can you"...)
#         "q"   -> question,   gets light prefixes ("hey orvis", "tell me"...)
#         "raw" -> used as is
# ----------------------------------------------------------------------------
GROUPS = []


def add(label, kind, templates):
    GROUPS.append((label, kind, templates))


# ---------------- GENERAL_QA ----------------
add(QA_S, "q", ["what is {topic}", "explain {topic} in simple words", "define {topic}",
                "how does {topic} work", "tell me about {topic}", "why is {topic} important",
                "give me an example of {topic}", "what are the advantages of {topic}",
                "summarize {topic} in two lines", "difference between {pair}",
                "how is {pair} different", "explain {topic} like i am five",
                "what do you mean by {topic}", "can you teach me {topic}",
                "i did not understand {topic} please explain",
                "write a {lang} function to {codetask}", "how do i {codetask} in {lang}",
                "what is {math}", "calculate {math}", "convert {unit}",
                "translate {phr} to {tolang}", "how do you say {phr} in {tolang}",
                "what are the types of {topic}", "list the main uses of {topic}"])
add(QA_H, "q", ["what happened in {year}", "when did {hist} happen", "what led to {hist}",
                "who won {evyear}", "tell me about the life of {person}",
                "who was {person}", "what was the cause of {hist}",
                "give me a short history of {hist}"])

# ---------------- CHAT ----------------
CHAT_UTT = ["hello", "hi", "hey there", "good morning", "good afternoon", "good evening",
            "good night", "namaste", "hey orvis", "hello orvis", "hi buddy", "what's up",
            "how are you", "how are you doing today", "how is your day going",
            "what are you doing", "are you there", "can you hear me", "tell me a joke",
            "make me laugh", "tell me something interesting", "i am feeling bored",
            "i am tired today", "i had a rough day", "i am so happy today",
            "i am feeling sad", "thank you", "thanks a lot", "you are awesome",
            "you are so smart", "who are you", "what is your name", "what can you do",
            "who made you", "motivate me", "give me some motivation", "let's just talk",
            "can we chat for a while", "i miss my friends", "i am excited about the weekend",
            "cheer me up", "i feel lonely", "you are funny", "what do you think about life",
            "do you like music", "are you a robot", "i am nervous about my exam",
            "can you be my friend", "tell me a fun fact", "i don't feel like studying today",
            "bye", "see you later", "talk to you tomorrow", "that was helpful",
            "i am proud of myself today", "what's your favorite color", "do you ever get tired",
            "i just wanted to say hi", "how was your day", "how do you feel today"]
add(CHAT, "raw", chunk_slot("chat", CHAT_UTT, 9))
add(MEM_SET, "cmd", ["remember that {memfact}", "note that {memfact}", "keep in mind that {memfact}",
                     "save this in your memory {memfact}", "store this in memory that {memfact}",
                     "please memorize that {memfact}"])
add(MEM_GET, "q", ["do you remember my name", "what do you know about me",
                   "what did i tell you yesterday", "what did we talk about last time",
                   "recall our last conversation", "what did i ask you earlier today",
                   "do you remember what i said last week", "what did i say about my birthday",
                   "what was the last thing i told you", "what have i told you about myself"])

# ---------------- RAG ----------------
add(RAG_P, "cmd", ["answer this using my private documents", "according to my {doc} what is {topic}",
                   "from my {doc} explain {topic}", "what does my {doc} say about {topic}",
                   "summarize my {doc}", "use my documents to explain {topic}",
                   "based on my {doc} give me the key points on {topic}",
                   "quiz me from my {topic} notes", "find my private notes about {topic}",
                   "what did my professor mention about {topic} in the lecture notes",
                   "check my {doc} and tell me about {topic}",
                   "using only my own files tell me about {topic}",
                   "read my {doc} and answer questions on {topic}",
                   "what is written in my {doc} regarding {topic}",
                   "pull the important points on {topic} from my {doc}",
                   "answer from my personal notes what is {topic}"])
add(RAG_V, "cmd", ["search my private knowledge base for {topic}", "query the knowledge base about {topic}",
                   "look in my vector database for {topic}", "retrieve relevant chunks about {topic} from the knowledge base",
                   "check my indexed documents for {topic}", "find similar passages about {topic} in my library",
                   "search my knowledge base", "look through my indexed files for {topic}",
                   "fetch context on {topic} from the vector store",
                   "run a semantic search on my knowledge base for {topic}",
                   "what does my knowledge base contain about {topic}",
                   "get the closest matching passages for {topic} from my database"])

# ---------------- WEB_SEARCH ----------------
add(WEB_C, "cmd", ["search for {webcur}", "google {webcur}", "look up {webcur} online",
                   "check {webcur}", "find {webcur} on the internet", "get me {webcur}",
                   "tell me {webcur}", "i need {webcur}", "what is {webcur}",
                   "show me {webcur}", "search the web for {webcur}", "any update on {webcur}",
                   "search for the latest news", "search latest python news",
                   "fetch {webcur} from the web", "i want to know {webcur}"])
add(WEB_S, "cmd", ["search the internet for {webstat}", "google {webstat}", "look up {webstat} on the web",
                   "browse the web for {webstat}", "find {webstat} online", "search online for {webstat}",
                   "search the internet", "search online", "can you look for {webstat} on google",
                   "get me some links for {webstat}", "web search {webstat}"])
add(WEB_H, "cmd", ["search online about {webhist}", "look up {webhist} on the internet",
                   "google {webhist}", "find articles about {webhist}",
                   "search the web for {webhist}", "read about {webhist} online"])

# ---------------- FILE_SEARCH ----------------
add(FS_S, "cmd", ["find my {ftype} files", "search my laptop for {ftype} files", "look for my {fnoun}",
                  "where is my {fnoun}", "locate {ftype} documents on my computer",
                  "show me all {ftype} files {loc}", "look {loc} for my {fnoun}",
                  "find my {topic} notes", "search for a file called {fname}",
                  "which file is named {fname}", "search my files", "find the biggest files {loc}",
                  "find recent {ftype} files", "find the {fnoun} document", "i can't find my {fnoun} file",
                  "list every {ftype} file {loc}", "is there a file named {fname} on my pc",
                  "search my computer for {fnoun}", "help me find my {fnoun}",
                  "find a file that looks like {fname}", "search for images of {topic} on my computer",
                  "locate the folder named {folder}", "find my {folder} folder",
                  "where did i save {fname}", "show me my {ftype} files"])
add(FS_H, "cmd", ["find the file i downloaded yesterday", "find files modified last week",
                  "show me files i created today", "find the {ftype} i edited last night",
                  "look for the {fnoun} i opened yesterday", "find files i changed this morning",
                  "locate the {fnoun} i saved last month", "show recently downloaded {ftype} files",
                  "which files did i work on yesterday", "find the {fnoun} from last week"])

# ---------------- FILE_CREATE ----------------
add(FC, "cmd", ["create a new folder called {folder} {loc}", "make a {ftype} file named {fname}",
                "create a text file {loc}", "new folder {folder}", "write a file {fname} with the text {content}",
                "make a directory {folder} {loc}", "generate a blank {ftype} document {loc}",
                "save this as a note named {folder}", "create a python file called {fname}",
                "start a new {ftype} file {loc}", "make me an empty folder named {folder}",
                "create a file called {fname} {loc}", "set up a new folder for {folder}",
                "add a new text file named {fname}", "make a new document called {fname}"])
add(FU, "cmd", ["add a line to {fname}", "rename {fname} to {fname2}", "append {content} to my {fname}",
                "move {fname} to {folder}", "edit {fname} and add {content}",
                "write {content} at the end of {fname}", "change the name of {fname} to {fname2}",
                "copy {fname} {loc}", "update {fname} with {content}"])

# ---------------- FILE_DELETE ----------------
add(FD, "cmd", ["delete my {fnoun}", "remove the file {fname}", "delete the folder {folder} {loc}",
                "erase my old {ftype} files", "get rid of {fname}", "permanently delete my {fnoun}",
                "clear everything {loc}", "trash the file {fname}", "empty the recycle bin",
                "wipe the {folder} folder", "delete all {ftype} files {loc}",
                "remove the {fnoun} from my computer", "i want to delete {fname}",
                "throw away the {folder} folder", "erase {fname} forever", "delete the {fnoun} file"])

# ---------------- OPEN_APP ----------------
add(APP_OPEN, "cmd", ["open {app}", "launch {app}", "start {app}", "run {app}", "fire up {app}",
                      "bring up {app}", "launch the {appb}", "open the {appb}", "open {app} app",
                      "switch to {app}", "i want to use {app}", "get {app} running",
                      "start the {app} application", "boot up {app}", "open up {app} for me"])
add(APP_CTRL, "cmd", ["close {app}", "quit {app}", "kill {app}", "minimize {app}",
                      "shut {app}", "exit {app}", "stop {app}", "close the {appb}",
                      "end the {app} application", "maximize {app}"])
add(SITE, "cmd", ["open {site} in the browser", "go to {site}", "take me to {site}",
                  "browse to the {site} website", "open the {site} website", "open {site}",
                  "launch {site} in chrome", "load {site}", "navigate to {site}",
                  "pull up {site} on the web", "open a new tab with {site}"])

# ---------------- DEVICE_CONTROL ----------------
add(DEV, "cmd", ["increase the volume", "turn the volume up", "set the volume to {pct} percent",
                 "mute the {audio}", "unmute the {audio}", "make the screen brighter",
                 "reduce the brightness", "set brightness to {pct} percent",
                 "turn on {radio}", "turn off {radio}", "switch off {radio}", "switch on {radio}",
                 "enable {mode}", "disable {mode}", "toggle {mode}", "lower the volume",
                 "decrease the brightness", "raise the volume to {pct}", "dim the screen",
                 "connect to {radio}", "volume {pct} percent", "turn {mode} on",
                 "make it louder", "make the display darker", "turn down the sound"])

# ---------------- SYSTEM_COMMAND ----------------
add(SYS_X, "cmd", ["shut down the computer", "shutdown my pc", "restart the laptop", "reboot the system",
                   "lock the screen", "lock my computer", "put the laptop to sleep",
                   "hibernate the system", "sign me out of windows", "log off",
                   "turn off the computer", "take a screenshot", "capture the screen",
                   "run the command {cmd}", "execute {cmd} in the command prompt",
                   "clear the terminal", "show running processes", "list all running tasks",
                   "power off the pc", "restart my computer now"])
add(SYS_SCH, "cmd", ["shut down the pc {sched}", "restart the laptop {sched}", "lock the screen {sched}",
                     "turn off the computer {sched}", "put the system to sleep {sched}",
                     "schedule a shutdown {sched}"])
add(SYS_CUR, "q", ["what time is it", "tell me the time", "what is the time now", "what's today's date",
                   "what day is it today", "how much battery is left", "check battery percentage",
                   "show cpu usage", "how much ram is being used", "how much free space is on the {drive}",
                   "what is my ip address", "what's the battery level", "is my laptop charging",
                   "how much disk space do i have left", "tell me today's date"])
add(REMIND, "cmd", ["remind me {rem} {when}", "set a reminder {rem} {when}", "set an alarm for {clock}",
                    "wake me up at {clock}", "set a timer for {mins} minutes",
                    "schedule a reminder {when}", "alarm for {clock}",
                    "ping me {rem} {when}", "create a reminder {rem} {when}",
                    "remind me {when}", "start a {mins} minute timer"])

# ---------------- UNKNOWN ----------------
UNK_UTT = ["my dog is sleeping", "the sky looks nice today", "my brother just came home",
           "i bought new shoes", "the bus was late", "dinner was great", "my phone fell down",
           "she is wearing a red dress", "the match was boring yesterday", "i saw a cat on the road",
           "lol", "hmm", "ok", "yes", "no", "maybe", "okay then", "um", "what", "nothing",
           "banana purple elephant", "table window running blue", "jumping seven paper cloud",
           "the the the", "that thing", "do it", "you know", "something", "whatever", "uh huh",
           "open", "delete", "search", "create", "find", "the", "and then", "so yeah",
           "my neighbour has a new car", "the tea is cold", "he went to the market",
           "my pen is blue", "it is very noisy here", "the door is open", "we had rice for lunch",
           "asdf jkl", "qwerty uiop", "zxcv bnm", "xqzt plorb", "mmm ghf wrt", "bzzt kloop narf",
           "123 456", "???", "...", "tomorrow maybe", "that one", "never mind", "forget it"]
add(UNK, "raw", chunk_slot("unk", UNK_UTT, 10))
add(UNK, "cmd", ["book a flight to delhi", "order a pizza from dominos", "call my mother",
                 "send a whatsapp message to rahul", "post this photo on instagram",
                 "pay my electricity bill", "book a cab to the airport",
                 "order groceries from bigbasket", "book two tickets for the movie",
                 "transfer money to my friend", "recharge my mobile",
                 "book a table at a restaurant", "apply for a leave at my office",
                 "buy a new phone for me"])
# NEGATIONS: "do not <command>" must NEVER be executed -> UNKNOWN
add(UNK, "raw", ["do not delete my {fnoun}", "don't delete my {folder} folder", "never delete {fname}",
                 "please do not shut down the computer", "don't open {app}", "do not restart the laptop",
                 "i said do not search the web", "stop do not delete anything",
                 "no don't create a new folder", "don't turn off the wifi", "do not close {app}",
                 "never remove my {fnoun}", "do not lock the screen", "don't mute the speakers",
                 "do not rename {fname}", "i do not want you to delete {fname}",
                 "don't launch {app} right now", "do not erase my {ftype} files"])

# ----------------------------------------------------------------------------
# EXTRA PARAPHRASE TEMPLATES - every core verb/phrase should appear in several
# different templates, otherwise a held-out template makes it "unseen vocabulary".
# ----------------------------------------------------------------------------
add(QA_S, "q", ["who is {person}", "what is {person} famous for", "what does {topic} mean",
                "i want to learn about {topic}", "help me understand {topic}", "what exactly is {topic}",
                "break down {topic} for me", "describe {topic}", "elaborate on {topic}",
                "how can i {codetask} using {lang}", "code to {codetask} in {lang}", "work out {math}",
                "what's {math}", "how much is {math}", "tell me how to say {phr} in {tolang}",
                "could you clarify {topic}", "what is meant by {topic}", "explain the concept of {topic}"])
add(QA_H, "q", ["what caused {hist}", "when did {hist} take place", "what was the outcome of {hist}",
                "describe {hist}", "why did {hist} happen", "what was going on in {year}",
                "who won in {evyear}", "what do you know about {person}"])

SLOTS["chat_more"] = []
CHAT_MORE = ["hey", "hello there", "morning orvis", "evening", "yo orvis", "howdy", "how's it going",
             "how have you been", "what's new", "nice to meet you", "good to see you", "thanks orvis",
             "thank you so much", "i appreciate it", "great job", "well done", "that's cool", "wow",
             "haha that's funny", "i'm bored", "i'm worried about tomorrow", "i feel stressed",
             "i'm happy", "i love talking to you", "can you keep me company", "say something nice",
             "what's your favorite food", "do you have feelings", "are you smart", "tell me a story",
             "give me a riddle", "entertain me", "i can't sleep", "goodnight orvis", "bye bye",
             "take care", "i'm so tired", "what should we talk about", "you make me smile",
             "how old are you"]
add(CHAT, "raw", chunk_slot("chatx", CHAT_MORE, 6))
add(MEM_SET, "cmd", ["please remember {memfact}", "add to memory that {memfact}",
                     "make a note in memory {memfact}", "from now on remember that {memfact}",
                     "memorize {memfact}", "make a note that {memfact}"])
add(MEM_GET, "q", ["what did i say last time", "did i tell you about my sister",
                   "what do you remember about me", "what was our previous chat about",
                   "do you know my favorite color", "have i mentioned my birthday before",
                   "what did i tell you about my exam", "can you recall what i said earlier"])

add(RAG_P, "cmd", ["look at my {doc} and explain {topic}", "in my {doc} where is {topic} discussed",
                   "give me an answer grounded in my {doc} about {topic}", "refer to my {doc} for {topic}",
                   "search inside my {doc} for {topic}", "which part of my {doc} covers {topic}",
                   "make flashcards from my {doc} on {topic}", "my notes on {topic} what do they say",
                   "consult my {doc} regarding {topic}", "retrieve {topic} from my {doc}",
                   "answer using only my {doc}", "what do my own {doc} say about {topic}"])
add(RAG_V, "cmd", ["semantic search for {topic} in my knowledge base", "query my vector store about {topic}",
                   "find the top matching chunks for {topic}", "look up {topic} in the knowledge base",
                   "search the embeddings database for {topic}", "pull related documents about {topic} from the index",
                   "ask the knowledge base about {topic}", "knowledge base lookup {topic}",
                   "search my private knowledge base", "check the vector database for {topic}"])

add(WEB_C, "cmd", ["can you tell me {webcur}", "please find {webcur}", "i'd like to know {webcur}",
                   "search the web and tell me {webcur}", "lookup {webcur}", "do an online search for {webcur}",
                   "see {webcur} on google", "what's {webcur}", "check online for {webcur}",
                   "give me {webcur}", "search for the latest news on {topic}"])
add(WEB_S, "cmd", ["google search {webstat}", "find me some info on {webstat} from the internet",
                   "search up {webstat}", "i want links about {webstat}", "do a web search on {webstat}",
                   "search the internet for information on {topic}", "look online for {webstat}"])
add(WEB_H, "cmd", ["search the internet about {webhist}", "find info online on {webhist}",
                   "web search {webhist}", "google the story of {webhist}"])

add(FS_S, "cmd", ["where can i find my {fnoun}", "find {fname} on my laptop", "search through {loc} for {ftype} files",
                  "see if my {fnoun} exists", "locate my {fnoun} file", "pull up the list of {ftype} files {loc}",
                  "can you track down my {fnoun}", "find all files named {fname}",
                  "which {ftype} files are {loc}", "look up my {fnoun} on my pc",
                  "search my files for {fnoun}", "find files about {topic} {loc}",
                  "look for {fname} on my computer", "check if i have a {ftype} file about {fnoun}"])
add(FS_H, "cmd", ["find the {ftype} i downloaded yesterday", "show files from last week",
                  "find what i was working on yesterday", "locate files i touched today",
                  "look for files i downloaded this week", "find the {fnoun} i made last month"])

add(FC, "cmd", ["make a new folder named {folder} {loc}", "create folder {folder}", "add a new folder {folder} {loc}",
                "create an empty {ftype} file named {fname}", "build a new {ftype} document {loc}",
                "save a new file {fname} {loc}", "make a {folder} directory", "put a new file named {fname} {loc}",
                "create a blank file {fname}", "generate a new folder for {folder}"])
add(FU, "cmd", ["append a line to {fname}", "rename the file {fname}", "relocate {fname} to {folder}",
                "insert {content} into {fname}", "change {fname} to {fname2}", "type {content} in {fname}",
                "put {content} in {fname}"])

add(FD, "cmd", ["remove my {fnoun}", "delete {fname}", "erase the folder {folder}", "get rid of the {fnoun}",
                "dispose of {fname}", "discard my old {ftype} files", "remove all {ftype} files {loc}",
                "wipe {fname}", "delete everything {loc}", "purge the {folder} folder",
                "remove the folder named {folder}", "scrap the {fnoun} file", "delete the old {fnoun}",
                "get rid of my {ftype} files {loc}"])

add(APP_OPEN, "cmd", ["open the {app} application", "please start {app}", "get {app} up", "load {app}",
                      "activate {app}", "i need {app} opened", "run the {app} program", "start up {app}",
                      "open {app} quickly", "can we open {app}"])
add(APP_CTRL, "cmd", ["close the {app} window", "terminate {app}", "force quit {app}", "exit from {app}",
                      "minimize the {app} window", "stop running {app}", "close {app} app",
                      "quit the {app} application"])
add(SITE, "cmd", ["visit {site}", "open {site} website in chrome", "go to the {site} site",
                  "head over to {site}", "bring up the {site} page", "launch the {site} page",
                  "go on {site}", "i want to see {site}"])

add(DEV, "cmd", ["make the volume louder", "make the volume lower", "silence the {audio}", "mute my {audio}",
                 "switch {radio} off", "activate {mode}", "deactivate {mode}", "brightness up",
                 "brightness down", "increase screen brightness to {pct}", "turn {radio} on",
                 "turn {radio} off", "set sound level to {pct}", "put {mode} on", "shut off {radio}",
                 "bump up the volume", "make the screen dimmer", "make the screen darker",
                 "unmute my {audio}", "set the volume level to {pct}"])

add(SYS_X, "cmd", ["lock this computer", "shut the system down", "reboot the pc", "restart windows",
                   "sleep the pc", "take a picture of the screen", "grab a screenshot", "run {cmd}",
                   "list running programs", "screenshot the screen", "log me out of the pc",
                   "switch off the laptop", "execute the command {cmd}"])
add(SYS_SCH, "cmd", ["shut down my laptop {sched}", "reboot the system {sched}", "sleep the pc {sched}",
                     "log me out {sched}", "turn off the pc {sched}", "restart the computer {sched}"])
add(SYS_CUR, "q", ["what's the time", "current time please", "what is the date today", "what's the date",
                   "which day is today", "battery status", "how much charge is left", "cpu load",
                   "memory usage", "free disk space on the {drive}", "show my ip", "what's my ip",
                   "what time is it right now", "how much storage is left on the {drive}"])
add(REMIND, "cmd", ["set up a reminder {rem} {when}", "alarm at {clock}", "set a {mins} minute alarm",
                    "countdown {mins} minutes", "timer {mins} minutes", "notify me {rem} {when}",
                    "set my alarm for {clock}", "begin a {mins} minute countdown"])

add(UNK, "raw", ["i don't want you to open {app}", "please never launch {app}", "don't search for {fnoun}",
                 "do not create {fname}", "never restart my pc", "don't increase the volume",
                 "do not run {cmd}", "i don't want to shut down", "don't touch my {folder} folder",
                 "do not move {fname}", "stop don't open {app}", "no do not search the internet"])

# ----------------------------------------------------------------------------
# WRAPPERS (surface variation: politeness, Indian-English flavour)
# ----------------------------------------------------------------------------
CMD_PRE = ["", "", "", "please ", "can you ", "could you ", "could you please ", "hey orvis ",
           "orvis ", "bhai ", "kindly ", "i want you to ", "i need you to "]
CMD_SUF = ["", "", "", " please", " for me", " now", " quickly", " yaar"]
Q_PRE = ["", "", "", "orvis ", "hey orvis ", "please ", "bhai ", "quickly "]
Q_SUF = ["", "", "", " please", " yaar"]
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def fill(template, rng):
    names = PLACEHOLDER.findall(template)
    vals = {n: rng.choice(SLOTS[n]) for n in names}
    # avoid "rename x to x"
    if "fname" in vals and "fname2" in vals:
        guard = 0
        while vals["fname"].split(".")[0] == vals["fname2"].split(".")[0] and guard < 20:
            vals["fname2"] = rng.choice(SLOTS["fname2"])
            guard += 1
    return template.format(**vals)


def wrap(text, kind, rng):
    if kind == "cmd":
        return (rng.choice(CMD_PRE) + text + rng.choice(CMD_SUF)).strip()
    if kind == "q":
        return (rng.choice(Q_PRE) + text + rng.choice(Q_SUF)).strip()
    return text


def generate(seed, per_template, per_route):
    rng = random.Random(seed)
    rows = []
    for g_idx, (label, kind, templates) in enumerate(GROUPS):
        for t_idx, tpl in enumerate(templates):
            tid = f"{label['route']}#{g_idx}.{t_idx}"
            seen = set()
            slots_n = len(PLACEHOLDER.findall(tpl))
            target = per_template if slots_n else 1
            attempts = 0
            while len(seen) < target and attempts < target * 8:
                attempts += 1
                base = fill(tpl, rng)
                seen.add(base)
                if kind != "raw" and rng.random() < 0.75:
                    seen.add(wrap(base, kind, rng))
            for text in sorted(seen):   # sorted: set order differs per process -> keep output reproducible
                rows.append({"text": text.lower().strip(), **label, "template_id": tid})
    # de-duplicate identical text; drop texts that carry two different labels
    by_text = defaultdict(list)
    for r in rows:
        by_text[r["text"]].append(r)
    clean = []
    conflicts = 0
    for text, group in by_text.items():
        sigs = {tuple(g[h] for h in HEADS) for g in group}
        if len(sigs) > 1:
            conflicts += 1
            continue
        clean.append(group[0])
    # balance: cap each route at per_route, sampling across its templates evenly
    by_route = defaultdict(list)
    for r in clean:
        by_route[r["route"]].append(r)
    final = []
    for route, items in by_route.items():
        rng.shuffle(items)
        final.extend(items[:per_route])
    return final, conflicts


def split(rows, seed, ratios=(0.70, 0.15, 0.15)):
    """Greedy template-grouped, route-stratified split."""
    rng = random.Random(seed)
    by_route = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_route[r["route"]][r["template_id"]].append(r)
    out = {"train": [], "validation": [], "test": []}
    names = ["train", "validation", "test"]
    for route, groups in by_route.items():
        total = sum(len(g) for g in groups.values())
        target = {n: total * ratio for n, ratio in zip(names, ratios)}
        cur = {n: 0 for n in names}
        ids = list(groups)
        rng.shuffle(ids)
        ids.sort(key=lambda t: -len(groups[t]))  # big groups first -> better balance
        for tid in ids:
            n = max(names, key=lambda k: target[k] - cur[k])
            out[n].extend(groups[tid])
            cur[n] += len(groups[tid])
    # no identical sentence may sit in two splits
    train_txt = {r["text"] for r in out["train"]}
    out["validation"] = [r for r in out["validation"] if r["text"] not in train_txt]
    val_txt = {r["text"] for r in out["validation"]}
    out["test"] = [r for r in out["test"] if r["text"] not in train_txt and r["text"] not in val_txt]
    for k in out:
        rng.shuffle(out[k])
    return out


def write_csv(path, rows, extra=None):
    cols = ["text"] + HEADS + (extra or [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-template", type=int, default=9, help="max sentences per template")
    ap.add_argument("--per-route", type=int, default=320, help="cap per route (balance)")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows, conflicts = generate(a.seed, a.per_template, a.per_route)
    parts = split(rows, a.seed)
    all_rows = parts["train"] + parts["validation"] + parts["test"]
    write_csv(os.path.join(a.out, "router_dataset.csv"), all_rows)
    for name, part in parts.items():
        write_csv(os.path.join(a.out, f"{name}.csv"), part)
    meta = [dict(r, split=n) for n, p in parts.items() for r in p]
    write_csv(os.path.join(a.out, "router_dataset_meta.csv"), meta, extra=["template_id", "split"])

    print(f"seed={a.seed}  total={len(all_rows)}  conflicts dropped={conflicts}")
    for n, p in parts.items():
        print(f"  {n:<10} {len(p):>5}   templates={len({r['template_id'] for r in p})}")
    print("\nper-route counts (train/val/test):")
    for route in sorted({r['route'] for r in all_rows}):
        c = [sum(1 for r in parts[n] if r["route"] == route) for n in ("train", "validation", "test")]
        print(f"  {route:<15} {c[0]:>4} {c[1]:>4} {c[2]:>4}")
    for h in HEADS[1:]:
        print(f"\n{h}:", dict(Counter(r[h] for r in all_rows)))


if __name__ == "__main__":
    main()
