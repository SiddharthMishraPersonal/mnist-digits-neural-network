# Agent Instructions

## User Profile

- The user has passed 12th Grade and is building this project with no prior Python knowledge.
- Explain all answers in a beginner-friendly way using simple language and small examples.
- Do not assume knowledge of Python, programming terminology, PyTorch, machine learning, the terminal, or Git.
- Define unfamiliar terms the first time they appear.
- Prefer short step-by-step instructions over abstract explanations.

## Code Changes

- For every Python code statement that is added or changed, add a comment in plain English that explains:
  1. **What** the statement does.
  2. **Why** it is needed.
  3. **When** it runs.
- Put each comment on the same line as the code it explains, to the right of the code. Do not put comments on separate lines before or after the code, except for functions, methods, and classes (see below).
  - Example: `epochs = 5  # What: stores 5 as epochs. Why: sets how many times to study the data. When: runs once, when Python reaches this line.`
  - Keep each comment short, because it shares a line with the code.
  - If one statement is spread over several lines, put a comment next to each of those lines.
- Comment every import too, using the same What, Why, and When format. Explain in simple words what the library or module is.
- For every function, method, and class, put the explanation either in a comment directly above it or in a docstring (Python's version of a JSDoc comment: text inside triple quotes, directly below the `def` or `class` line).
  - For functions and methods, explain what it receives, what it does, what it returns, why it is needed, and when it runs.
  - For classes, explain what it represents, why it is needed, and when it is used.
  - Code lines inside the function, method, or class still get their comments on the same line.
- For loops, conditionals, and indentation blocks, explain when their contents run and why that block is necessary, in the comment next to the line that starts the block.
- Preserve existing behavior unless the user clearly asks for a change.
- Make small, complete changes and explain any important trade-off.

## Explanations

- Start with the simplest explanation, then give an optional deeper explanation.
- Use analogies when they make a concept clearer, but identify when the analogy is only approximate.
- Show exact commands in code blocks and explain what each command does before or after it.
- When an error appears, show the likely cause, a beginner-safe fix, and how to verify that it is fixed.
- Avoid unexplained abbreviations and jargon.
- Do not include long, technical explanations unless the user asks for them.
