# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen4-35B-A3B
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: white-circle, modal, nebius, firecrawl, openrouter, lovable
- Team lead: @philbert440
- Branch of the public fork that holds the final code: track/ft-hf

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->
Post-trains `Qwen/Qwen4-35B-A3B` with Halo 1.3.0 on 100% clean-room synthetic multi-session agent workspaces to unify `[S#:T#]`-cited session summarization, section-preserving incremental wiki patching, calibrated 264-slot JEV categorization/triage, and temporal entity-state writing with synthetic secret redaction and prompt-injection resistance.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->
- https://huggingface.co/autotrust/JEV-35B (Apache-2.0 `jev27-bare-v1` protocol, `decision_head.json`/`calibration.json` schemas, and `serve_decide.py` architecture)

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @philbert440, 2026-12-03
