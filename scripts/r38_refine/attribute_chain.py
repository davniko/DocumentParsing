"""Lineage shared by the reader, aggregate comparisons and call accounting."""

from scripts.r38_supervision.store import check, encode, sha

VERSION = "local_citations_v1"


def previous_digest(prior):
    """The third binding covers both failed responses, costs, codes and requests."""
    first = prior["previous_attempt"] if prior else None
    check(
        first
        and first["previous_attempt"] is None
        and first["call_id"] < prior["call_id"]
        and all(
            row["status"] == "answered"
            and row["errors"]
            and isinstance(row["errors"], list)
            and all(isinstance(e, str) and e and not e.startswith("api:") for e in row["errors"])
            and row["decisions"] is None
            and row["training_approved"] is False
            and row["binding"]["attempt"] == n
            for n, row in enumerate((first, prior), 1)
        ),
        "Clarification requires two structurally invalid answers",
    )
    return sha(encode(prior))


def version(binding):
    if binding["attempt"] == 3:
        digest = binding.get("previous_sha256")
        check(
            binding.get("clarification") == VERSION
            and isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest),
            "Missing attribute clarification receipt",
        )
    else:
        check(
            not ({"previous_sha256", "clarification"} & binding.keys()),
            "Unexpected attribute clarification",
        )


def attempts(last):
    """Oldest first. Only a structurally failed answer admits another attempt."""
    history = []
    while last is not None:
        check(
            isinstance(last, dict) and "previous_attempt" in last and len(history) < 3,
            "Invalid attribute history",
        )
        history.append(last)
        last = last["previous_attempt"]
    history.reverse()
    for n, row in enumerate(history, 1):
        b, prior = row["binding"], row["previous_attempt"]
        check(
            type(b["attempt"]) is int
            and b["attempt"] == n
            and (
                prior is None
                or (
                    prior["status"] == "answered"
                    and prior["errors"]
                    and prior["decisions"] is None
                    and prior["call_id"] < row["call_id"]
                )
            ),
            "Invalid attribute repair",
        )
        version(b)
        if n == 3:
            check(b["previous_sha256"] == previous_digest(prior), "Changed attribute history")
    return history
