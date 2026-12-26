"""A small grammar as a state machine over characters, and the token masks that follow from it.

The grammar accepts one shape of JSON object and nothing else:

    {"name": "<1 to 12 letters or spaces>", "age": <1 to 3 digits>}

The model writes tokens, not characters, and a token can be several characters long. So a
token is legal in a state when all of its characters can be read from that state in order.
"""

import string

import torch

LETTERS = set(string.ascii_letters + " ")
DIGITS = set(string.digits)
# A string piece must be matched exactly. A (characters, least, most) piece repeats.
PIECES = ['{"name": "', (LETTERS, 1, 12), '", "age": ', (DIGITS, 1, 3), "}"]

# A state is (which piece, how many characters of it have been read).
START, DONE = (0, 0), (len(PIECES), 0)
STATES = [(i, n) for i, piece in enumerate(PIECES)
          for n in range(len(piece) if isinstance(piece, str) else piece[2] + 1)] + [DONE]
INDEX = {state: s for s, state in enumerate(STATES)}  # a number for each state


def step(state, ch):
    """The state after reading one character, or None if the grammar forbids it there."""
    if state == DONE:
        return None  # the object is complete: nothing may follow
    i, n = state
    piece = PIECES[i]
    if isinstance(piece, str):
        if piece[n] != ch:
            return None
        return (i, n + 1) if n + 1 < len(piece) else (i + 1, 0)
    chars, least, most = piece
    if ch in chars and n < most:
        return (i, n + 1)  # one more repeat
    if n >= least:
        return step((i + 1, 0), ch)  # enough repeats: it may start the next piece
    return None


def walk(state, text):
    """Read a whole string from a state. None as soon as one character is forbidden."""
    for ch in text:
        state = step(state, ch)
        if state is None:
            return None
    return state


def token_row(s, vocab, eos):
    """For state number s: the state each token of the vocabulary leads to, or -1 if forbidden."""
    row = []
    for text in vocab:
        end = walk(STATES[s], text) if text else None  # an empty token goes nowhere
        row.append(-1 if end is None else INDEX[end])
    row[eos] = s if STATES[s] == DONE else -1  # stop only when the object is complete
    return row


def compile_table(vocab, eos):
    """Every state against every token, once. The result answers any later step by lookup."""
    return torch.tensor([token_row(s, vocab, eos) for s in range(len(STATES))])  # (states, V)
