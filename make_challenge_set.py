"""
make_challenge_set.py - writes data/challenge_test.csv
Hand-written sentences that deliberately use wording the templates do NOT use
(paraphrases, slang, Hinglish, confusable pairs, negations). Never train on this
file - it is your honest "real world" check. Add your own lines freely.
"""
import csv
from generate_dataset import (HEADS, QA_S, QA_H, CHAT, MEM_GET, MEM_SET, RAG_P, RAG_V, WEB_C, WEB_S,
                              WEB_H, FS_S, FS_H, FC, FU, FD, APP_OPEN, APP_CTRL, SITE, DEV, SYS_X,
                              SYS_CUR, SYS_SCH, REMIND, UNK)

ROWS = [
    # FILE_SEARCH
    ("locate PDF documents on my laptop", FS_S), ("where did i put my resume", FS_S),
    ("is there any excel sheet about budget on my pc", FS_S), ("dig up the invoice i got last month", FS_H),
    ("find that presentation i worked on yesterday", FS_H), ("hunt for my python project", FS_S),
    ("see if i have a file named notes.txt", FS_S), ("show me every video file in downloads", FS_S),
    ("bhai mera resume pdf dhundo", FS_S), ("search my files", FS_S),
    # FILE_CREATE / UPDATE
    ("make an empty folder named backup on the desktop", FC), ("start a new text file called ideas", FC),
    ("put a new python file called test in my projects folder", FC), ("jot down buy milk in todo.txt", FU),
    # FILE_DELETE
    ("wipe out the old screenshots folder", FD), ("remove report.docx i do not need it anymore", FD),
    ("trash everything in downloads", FD), ("get rid of my old photos folder", FD),
    # OPEN_APP / SITE
    ("launch the Chrome browser", APP_OPEN), ("fire up vs code", APP_OPEN), ("bring up the calculator", APP_OPEN),
    ("shut chrome", APP_CTRL), ("get me to github", SITE), ("open youtube", SITE),
    ("kholo whatsapp", APP_OPEN),
    # DEVICE_CONTROL
    ("crank up the volume", DEV), ("dim the screen a bit", DEV), ("turn the wifi off", DEV),
    ("silence the speakers", DEV), ("put bluetooth on", DEV),
    # SYSTEM_COMMAND
    ("power off the pc", SYS_X), ("what's the battery level", SYS_CUR), ("reboot in ten minutes", SYS_SCH),
    ("snap a screenshot", SYS_X), ("wake me at 6 am", REMIND), ("what's the time right now", SYS_CUR),
    ("remind me to call mom tomorrow at 5 pm", REMIND),
    # WEB_SEARCH
    ("what's the cricket score right now", WEB_C), ("any news about the election today", WEB_C),
    ("is it going to rain tomorrow in surat", WEB_C), ("find me good tutorials on docker online", WEB_S),
    ("what is the dollar rate today", WEB_C), ("search for the latest news", WEB_C),
    ("search the internet", WEB_S), ("look up the history of the internet online", WEB_H),
    # RAG
    ("using my own notes explain deadlock", RAG_P), ("what does my project report say about testing", RAG_P),
    ("dig into my knowledge base for transformers", RAG_V), ("search my private knowledge base", RAG_V),
    ("answer this using my private documents", RAG_P), ("find my private notes about machine learning", RAG_P),
    # GENERAL_QA
    ("describe how a hash table works", QA_S), ("what is the capital of france", QA_S),
    ("when did the berlin wall fall", QA_H), ("write a python function to reverse a list", QA_S),
    ("explain recursion with an example", QA_S), ("what happened in 2020", QA_H),
    ("what is python", QA_S),
    # CHAT / MEMORY
    ("yo orvis how's it going", CHAT), ("i'm kinda sad today", CHAT), ("cheer me up", CHAT),
    ("thanks buddy", CHAT), ("do you remember what i told you yesterday", MEM_GET),
    ("remember that my exam is on friday", MEM_SET),
    # UNKNOWN (out-of-domain, fragments, negations, unsupported actions)
    ("the cat is on the sofa", UNK), ("purple monkey dishwasher", UNK), ("do not erase my files", UNK),
    ("arrange a taxi to the airport", UNK), ("my dog is sleeping", UNK), ("don't open chrome", UNK),
    ("never shut down my laptop", UNK), ("xyz abc qrs", UNK), ("hmm okay", UNK),
]


def main(path="data/challenge_test.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text"] + HEADS)
        w.writeheader()
        for text, lab in ROWS:
            w.writerow({"text": text.lower(), **{h: lab[h] for h in HEADS}})
    print(f"wrote {len(ROWS)} rows -> {path}")


if __name__ == "__main__":
    main()
