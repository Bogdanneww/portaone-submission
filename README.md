# PortaOne BaD-2026 — Digital Puzzle

## Algorithm

The program uses an exact Mixed-Integer Linear Programming (MILP) model.

It chooses:

- which fragments are used;
- the start and end vertices;
- which vertices belong to the selected trail;
- a connectivity flow from the start vertex through all selected vertices.

The objective maximizes the number of selected fragments. The flow constraint
prevents disconnected cycles from being added to the answer. After optimization,
the selected fragments are ordered with Hierholzer's algorithm and the result
is checked again.

This is an exact optimization, not a heuristic.

## Requirements

Python 3.10+ and NumPy/SciPy:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

SciPy's `milp` uses the HiGHS optimizer.

## Input

Put the input file next to `solution.py` and name it `source.txt`.

Use one fragment per line. Fragments must contain decimal digits only and at
least two digits. Blank lines are ignored. Leading zeroes are preserved.

The program does not assume that there are exactly 142 fragments, and duplicate
fragments are treated as separate fragments according to their input lines.

## Run

```bash
python solution.py
```

The program prints the number of input fragments, number used, result length,
and the final digit string.

## Attribution

The implementation was developed with assistance from AI tools (OpenAI ChatGPT
and Google Gemini) for algorithm discussion and code review. The final code was
written and tested for this task; no external source code was copied verbatim.
