"""Checking the platform's answer keys before anything trains on them.

Some keys in the source data are wrong: arithmetic slips, and problems whose
figure was lost when the text was extracted, leaving a question that cannot be
answered from what remains. A model solves each problem on its own and the
records whose key it disputes are dropped, so that no student is scored against
an answer that is not the right one.

This step calls a language model, so it needs credentials and it costs money.
Run it once and keep the result.

    python -m studentsim.data.math.audit --raw data/math/raw --out data/math/audit_excluded.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

from studentsim.baselines import AzureOpenAIClient
from studentsim.core.llm import Message
from studentsim.data.math.problems import clean_text
from studentsim.data.math.rosters import choose_students, count_free_text
from studentsim.data.math.splits import answer_keys

csv.field_size_limit(sys.maxsize)

SYSTEM_PROMPT = """You are a careful mathematics expert verifying answer keys for middle-school math problems.

You will be shown a problem and a claimed correct answer. Your task:
1. Solve the problem independently.
2. Compare your answer to the claimed correct answer.
3. Output a verdict: AGREE or DISAGREE.

If you DISAGREE, you must briefly explain why and state YOUR answer.

Notes:
- The "claimed answer" comes from a real platform's answer key, but it may contain errors.
- Equivalent forms are AGREE (e.g., "0.5" vs "1/2", "x = -4" vs "-4").
- Pure formatting differences (extra spaces, decimal point styles) are AGREE.
- If the problem is ambiguous or asks something subtle that could legitimately have a different answer, prefer DISAGREE and explain.

Output format (plain text, no JSON):
VERDICT: AGREE
or
VERDICT: DISAGREE
MY_ANSWER: <your answer>
REASON: <one sentence>"""

USER_PROMPT = """Problem:
{problem}

Claimed correct answer: {answer}

Verify."""


_VERDICT = re.compile(r"VERDICT:\s*(\w+)")


def parse_verdict(reply: str) -> str:
    """``AGREE`` when the model accepts the key, anything else rejects it."""
    match = _VERDICT.search((reply or "").strip())
    return match.group(1).upper() if match else "UNPARSED"


def audit(
    client: AzureOpenAIClient,
    bodies: dict[str, str],
    keys: dict[str, str],
) -> dict[str, str]:
    """One verdict per problem, in the order the problems are given.

    Each problem is checked once with the service's default sampling and no
    cap on the reply. A request the service refuses or never answers comes
    back without a verdict, which rejects the key.
    """
    verdicts: dict[str, str] = {}
    for i, (problem_id, body) in enumerate(bodies.items(), 1):
        reply = client.chat_completion(
            [
                Message("system", SYSTEM_PROMPT),
                Message("user", USER_PROMPT.format(problem=body, answer=keys[problem_id])),
            ],
            temperature=None,
        )
        verdicts[problem_id] = parse_verdict(reply)
        if i % 100 == 0:
            print(f"  {i:,}/{len(bodies):,}")
    return verdicts


def fingerprint(row: dict[str, str]) -> str:
    """A problem's fingerprint: SHA-256 over its id, body and key as the CSV has them.

    Each field is prefixed with its length in bytes, so the fingerprint can
    only be matched by someone holding the problem itself.
    """
    digest = hashlib.sha256()
    for field in ("problem_id", "Problem Body", "Fill-in Answers"):
        value = (row.get(field) or "").encode("utf-8")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def resolve(problems_csv: Path, fingerprints: set[str]) -> list[int]:
    """The ids of the problems in ``problems_csv`` whose fingerprints are listed."""
    found: set[int] = set()
    matched: set[str] = set()
    with open(problems_csv, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mark = fingerprint(row)
            if mark in fingerprints:
                found.add(int(row["problem_id"]))
                matched.add(mark)
    unmatched = len(fingerprints - matched)
    if unmatched:
        raise SystemExit(
            f"{unmatched:,} of {len(fingerprints):,} listed problems are not in "
            f"{problems_csv} as listed; this copy of the dataset differs from the "
            "one the list was made from"
        )
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m studentsim.data.math.audit")
    parser.add_argument("--raw", type=Path, default=Path("data/math/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/math/audit_excluded.json"))
    parser.add_argument("--model", default="gpt-4o", help="the model that checks the keys")
    parser.add_argument(
        "--fingerprints",
        type=Path,
        help="write the list of the problems with these fingerprints instead of "
        "running the audit (data/math/audit_excluded.sha256 holds the released one)",
    )
    args = parser.parse_args(argv)

    if args.fingerprints:
        listed = {line.strip() for line in args.fingerprints.read_text().splitlines() if line.strip()}
        rejected = resolve(args.raw / "Problems.csv", listed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rejected))
        print(f"  {len(rejected):,} problems -> {args.out}")
        return 0

    interactions = args.raw / "Interactions.csv"
    keys = answer_keys(args.raw / "Problems.csv")

    # Only the problems the selected students actually worked on can reach a
    # dataset, so only those are worth paying to check.
    _, pooled = choose_students(count_free_text(interactions, set(keys)))
    attempted = set()
    with open(interactions, encoding="utf-8", newline="") as handle:
        students = set(pooled)
        for row in csv.DictReader(handle):
            if row.get("user_id") in students:
                attempted.add(str(row.get("problem_id")))

    bodies = {}
    with open(args.raw / "Problems.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            problem = str(row["problem_id"])
            if problem in keys and problem in attempted:
                bodies[problem] = clean_text(row.get("Problem Body") or "")

    print(f"Auditing {len(bodies):,} answer keys with {args.model} ...")
    verdicts = audit(AzureOpenAIClient(deployment=args.model), bodies, keys)

    rejected = sorted(int(p) for p, verdict in verdicts.items() if verdict != "AGREE")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rejected))
    print(f"  {len(rejected):,} of {len(bodies):,} keys rejected -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
