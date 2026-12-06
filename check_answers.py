"""Compare the numbers in each answer with the numbers in the reference answer.

Run after evaluation.py, from the same folder:  python check_answers.py
A low score means "read this one by hand", not "certainly wrong".
"""
import csv
import re
import sys


def numbers(text: str) -> set:
    cleaned = re.sub(r"\[[^\]]*\]", " ", text or "")  # drop [file, p.N] citations
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)  # 1,59,000 -> 159000
    return set(re.findall(r"\d+(?:\.\d+)?", cleaned))


def main(path: str = "ragas_results.csv") -> None:
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            wanted = numbers(row["reference"]) - numbers(row["user_input"])
            missing = sorted(wanted - numbers(row["response"]))
            found = len(wanted) - len(missing)
            flag = "CHECK" if missing else "ok"
            print(f"{flag:5} {found}/{len(wanted)}  {row['user_input'][:70]}")
            if missing:
                print(f"       missing: {', '.join(missing)}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
