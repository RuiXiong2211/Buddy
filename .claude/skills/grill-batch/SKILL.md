---
name: grill-batch
description: Stress-test a plan or design by exploring the whole decision tree first, then presenting every decision in one batched sheet. Use instead of grilling/grill-me whenever the user asks to be grilled.
---

Map the plan as a **design tree**: every decision branches into the decisions that hang off it. Walk the whole tree yourself before asking the user anything.

## 1. Explore (no questions to the user)

- Finding _facts_ is your job. Dispatch sub-agents in parallel to look up anything in the environment (code, configs, docs, tools). Never ask the user for something you could look up.
- For each decision, pick a recommended answer with a one-line reason.
- When a decision depends on another unanswered one, assume your recommendation for the parent and keep going. Record the assumption.
- Keep going until every branch is visited and nothing is silently assumed.

## 2. Present one decision sheet

Send all decisions in a single message, grouped by area, ordered so parents come before children:

```
❓ **Q1** - **<title>**: <question, options if relevant>
➡️ <recommended answer> — <why>

❓ **Q2** - **<title>** _(assumes Q1 = yes)_: <question>
➡️ <recommended answer> — <why>
```

Word each question so "yes" accepts the recommendation. End with: _Reply "all yes", or list exceptions, e.g. "all yes except Q3: B, Q7: no"._

## 3. Reconcile

- Apply the user's answers.
- Recheck only the questions whose assumed parent the user overrode. If those change, send one short follow-up sheet covering just them; otherwise don't ask again.
- Then summarise the settled decisions. Do not act on them until the user confirms the summary.
