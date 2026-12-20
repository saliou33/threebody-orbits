"""Topology of an orbit from its syzygy sequence.

A syzygy is an instant when the three bodies are collinear; we label it by
the body that sits in the middle (1, 2 or 3). On the shape sphere these are
crossings of the equator, which the three binary-collision points cut into
three arcs. Pairing consecutive crossings (down then up) gives a loop around
one or two collision points, i.e. an element of the free group on two
letters. We use the Li & Liao (2019) free-fall convention, checked against
their published words in tests/test_words.py:

    23 -> a, 32 -> A, 13 -> b, 31 -> B, 12 -> bA, 21 -> aB, ii -> (nothing)

The string is NOT freely reduced: for a free-fall (brake) orbit the path
retraces itself, so the reduced group element is trivial and the useful
information is the unreduced sequence.
"""

PAIR = {"23": "a", "32": "A", "13": "b", "31": "B", "12": "bA", "21": "aB",
        "11": "", "22": "", "33": ""}


def full_sequence(half: str) -> str:
    """Syzygy sequence over a full period of a brake orbit from its first half."""
    return half + half[::-1]


def word(seq: str) -> str:
    if len(seq) % 2:
        raise ValueError("a closed orbit crosses the equator an even number of times")
    return "".join(PAIR[seq[i:i + 2]] for i in range(0, len(seq), 2))


def reduce(w: str) -> str:
    """Free reduction (cancel xX and Xx)."""
    out: list[str] = []
    for c in w:
        if out and out[-1] != c and out[-1].lower() == c.lower():
            out.pop()
        else:
            out.append(c)
    return "".join(out)
