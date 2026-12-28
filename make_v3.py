"""Build train_v3.jsonl: organisers' puzzles + GSM8K (MIT licence) + generated puzzles of extra types.

python make_v3.py --train data/train.jsonl --out train_v3.jsonl
"""
import argparse
import json
import random
import re

R = random.Random(11)
NAMES = ["Ravi", "Meena", "Arjun", "Kavya", "Imran", "Neha", "Sahil", "Pooja"]
WORDS = ("BANANA LETTER COMMITTEE PARALLEL SUCCESS MISSISSIPPI ELEPHANT COFFEE BALLOON "
         "PEPPER TOMATO PENCIL ROCKET JUNGLE CAMERA").split()
GROUPS = {"fruits": "apple mango banana guava papaya", "vehicles": "car bus truck scooter tram",
          "animals": "tiger horse goat rabbit camel", "tools": "hammer chisel spanner drill saw",
          "colours": "red green blue yellow purple"}


def gen(kind):
    a, b = R.randint(2, 30), R.randint(2, 12)
    if kind == "ages":
        s, d, k = R.randint(5, 20), R.randint(18, 35), R.randint(2, 9)
        return (f"A father is {d} years older than his son. The son is {s} years old. "
                f"What will the father's age be after {k} years?",
                f"Father's age now = {s} + {d} = {s + d}.\nAfter {k} years = {s + d} + {k} = {s + d + k}.",
                s + d + k)
    if kind == "average":
        x = [R.randint(10, 90) for _ in range(4)]
        x[3] += (-sum(x)) % 4
        return (f"Find the average of {x[0]}, {x[1]}, {x[2]} and {x[3]}.",
                f"Sum = {' + '.join(map(str, x))} = {sum(x)}.\nAverage = {sum(x)} / 4 = {sum(x) // 4}.",
                sum(x) // 4)
    if kind == "ratio":
        p, q, m = R.randint(1, 7), R.randint(1, 7), R.randint(3, 20)
        t = (p + q) * m
        return (f"Rs {t} is shared between two friends in the ratio {p}:{q}. What is the first friend's share?",
                f"Total parts = {p} + {q} = {p + q}.\nOne part = {t} / {p + q} = {m}.\nFirst share = {p} x {m} = {p * m}.",
                p * m)
    if kind == "handshake":
        n = R.randint(4, 40)
        return (f"{n} people meet and each pair shakes hands exactly once. How many handshakes are there?",
                f"Each pair counts once, so handshakes = {n} x {n - 1} / 2 = {n * (n - 1) // 2}.",
                n * (n - 1) // 2)
    if kind == "work":
        m, d, k = R.randint(2, 9), R.randint(4, 15), R.randint(2, 4)
        return (f"{m * k} workers can finish a job in {d} days. How many days will {m} workers need?",
                f"Total work = {m * k} x {d} = {m * k * d} worker-days.\nDays = {m * k * d} / {m} = {k * d}.",
                k * d)
    if kind == "speed":
        v, t = R.randint(20, 90), R.randint(2, 9)
        return (f"A car travels {v * t} km at a steady {v} km per hour. How many hours does it take?",
                f"Time = distance / speed = {v * t} / {v} = {t}.", t)
    if kind == "remainder":
        n = R.randint(100, 999)
        return (f"What is the remainder when {n} is divided by {b}?",
                f"{n} = {b} x {n // b} + {n % b}.\nSo the remainder is {n % b}.", n % b)
    if kind == "count_letter":
        w = R.choice(WORDS)
        c = R.choice(w)
        pos = [str(i + 1) for i, x in enumerate(w) if x == c]
        return (f"How many times does the letter {c} appear in the word {w}?",
                f"Spell it: {'-'.join(w)}.\n{c} is at positions {', '.join(pos)}.\nCount = {len(pos)}.", len(pos))
    if kind == "reverse":
        w = R.choice(WORDS)
        k = R.randint(1, len(w))
        r = w[::-1]
        return (f"The word {w} is written backwards. Which letter is in position {k} of the new word?",
                f"Backwards: {'-'.join(r)}.\nPosition {k} holds {r[k - 1]}.", r[k - 1])
    if kind == "odd_one":
        g1, g2 = R.sample(sorted(GROUPS), 2)
        items = R.sample(GROUPS[g1].split(), 3)
        odd = R.choice(GROUPS[g2].split())
        items.append(odd)
        R.shuffle(items)
        return (f"Which is the odd one out: {', '.join(items)}? Answer with just the word.",
                f"The other three are {g1}.\n{odd} is not, so it is the odd one out.", odd)
    if kind == "percent":
        p, base = R.choice([5, 10, 20, 25, 40, 50, 75]), R.randint(2, 60) * 20
        new = base + base * p // 100
        return (f"An item costs Rs {base}. Its price rises by {p}%. What is the new price?",
                f"Increase = {p}% of {base} = {base * p // 100}.\nNew price = {base} + {base * p // 100} = {new}.", new)
    raise ValueError(kind)


KINDS = ["ages", "average", "ratio", "handshake", "work", "speed", "remainder",
         "count_letter", "reverse", "odd_one", "percent"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = [json.loads(line) for line in open(args.train)]
    random.Random(0).shuffle(base)
    rows = [{"question": r["question"], "solution": r["solution"]} for r in base[:8000]]

    from datasets import load_dataset
    gsm = list(load_dataset("openai/gsm8k", "main", split="train"))
    R.shuffle(gsm)
    for r in gsm[:4000]:
        work, ans = r["answer"].split("####")
        work = re.sub(r"<<.*?>>", "", work).strip()
        rows.append({"question": r["question"], "solution": f"{work}\nANSWER: {ans.strip().replace(',', '')}"})

    for kind in KINDS:
        for _ in range(360):
            q, work, ans = gen(kind)
            rows.append({"question": q, "solution": f"{work}\nANSWER: {ans}"})

    R.shuffle(rows)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("rows written:", len(rows))


if __name__ == "__main__":
    main()
