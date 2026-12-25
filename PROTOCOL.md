# Test protocol

Written before the held-out test was run. Anything changed afterwards is listed at the end.

## Main question

On dated UK law, does AsOf answer more questions correctly than ordinary RAG when both use the same small model on a laptop?

## Data

- **VersionQA-Legal**: 547 questions, 96 parts of 5 Acts, 355 dated versions, at a fixed revision.
- **Development, 84 questions.** Whole parts of Acts were set aside for these, so no part that a development question names also appears in the test.
- **Test, 463 questions.** Run once, after the settings below are frozen.
- Before the split, 54 randomly chosen questions were printed to see their format. Some are now in the test. No system had been built or tuned yet.
- Known answer-key errors are left as they are. Every system is marked against the same key.

## Systems

All use `qwen3.5:4b` for answers and `qwen3-embedding:0.6b` for search, at temperature 0.

| Name | What it is |
|---|---|
| Ordinary RAG | The paper's own 512-token chunks from all versions, closest 15, one prompt |
| Ordinary RAG with labels | The same, but each chunk also shows its document and version date. A fairer opponent |
| AsOf | This project |

A stratified sample of 100 test questions is also run through AsOf with Claude Opus 5.6 in place of the local model, to see what the small model costs.

## Marking

- Claude Sonnet 5.6 compares each answer with the answer key: correct or not. No partial credit.
- Before use, the judge was checked against 306 answers the paper's authors marked by hand.
- AsOf's marked text includes the clause it quotes, because the reader sees it too. The instructions say the answer itself must state the key facts.
- Because the baselines show no quoted clause, AsOf is also marked a second time on its written answer alone. Both results are reported.
- An error or missing answer counts as wrong. So does "I can't tell" when the key has an answer.

## Other tests

| Test | Size | Answer comes from |
|---|---|---|
| Dates | 101 test questions | Worked out from version dates, separately from the app's code |
| Everyday policies | 60 questions on 10 short policies, half not covered by the policy | Written by Claude from the policy text |
| Hidden effects | 10 policies (10 others were used for development) | Written by Claude with the policy |
| Wording or rule change | 200 real edits from documents not used in training | Labelled by Claude Opus 5.6 reading each edit, without seeing any other model's label. **Not labelled by a person** |

## What counts as success

1. AsOf beats ordinary RAG with labels, and the 95% range for the difference is above zero. Ranges come from resampling whole parts of Acts.
2. On date questions, AsOf never uses the wrong version.
3. The fine-tuned classifier is used in the app only if it beats the simple rules on these labelled edits, by the average F1 score of the two labels (macro F1). Rule changes wrongly called "wording only" are reported beside it, because that mistake does the most harm.

## Changes after the test

- **Labels (changed before any score was taken).** The plan was for a person to label the 200 edits. Claude Opus 5.6 labelled them instead. The classifier learned from labels drafted by Claude Sonnet 5.6, so its score may flatter it: both may share the same habits.
- **A bug found by the test.** Goal 2 failed: on some dated questions the small model said no date mattered, and AsOf then used today's version without saying so. It also refused some questions although it had found the clause they named. Both are fixed in code. The scores from the first run stay as the main result. The fix is checked on new questions: 100 date questions (new clauses, new wordings) and 60 everyday questions on ten policies not used in the first round. The main test is also repeated with the fix, only to check that nothing broke.
- **Claude comparison.** Five of its 100 answers failed because the list of lines was longer than this project allowed, a limit Claude had not been told about. Those five were run again with long lists cut to the limit, using the fixed version.
- **Ordinary RAG with labels** could not answer three questions, because the text was too long for the model's 8,192-token window. They count as wrong. Counting all three as right would add 0.6 points.
