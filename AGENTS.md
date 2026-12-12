# AGENTS.md

Rules for any agent (Codex, Copilot) writing or editing code in this repository.

## Code style
- Clean, scalable, easy-to-debug code. No clever one-liners, no unnecessary abstraction.
- Follow the official documentation patterns for every library used. Do not invent an idiom the library's own docs don't use.
- No comments except where the logic is genuinely non-obvious. Never comment what the code already says.
- No decorative captions, no hashtags, no emoji, anywhere in code, docstrings, commit messages, or README content.
- Explicit over magic: named constants over bare numbers, explicit imports over wildcard imports, typed function signatures.

## Writing style
- README, docs, commit messages, and PR descriptions read like a human engineer documenting their own work.
- No em dashes. No AI-sounding filler ("in today's fast-paced world", "it's worth noting", "let's dive in").
- State what was built and what it measures. Not what it "aims to" or "strives to" do.

## Workflow
- One short plain sentence per commit, lowercase, as a person would write it (example: fix pdf picking the wrong incident). No type prefixes, no scope brackets, no period at the end. Describe what changed, not how. Under 60 characters where possible. No emoji, no em dash, no marketing words. One change per commit.
- Every commit that touches retrieval or generation logic must leave the eval harness runnable, even if scores are incomplete.
- Never commit secrets, API keys, or .env files.
- Never commit generated result files outside the .gitkeep pattern already in .gitignore.

## Verification
- After generating code for any step, state the exact command that proves the step works and the output that confirms success.
