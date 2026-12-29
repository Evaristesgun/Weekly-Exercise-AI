# Proof similarity · Weekly Exercise

**Start with the [28 December reading card](2026-12-28.tex).** The issued exercise and correction keep their original questions, tests and grading. The card fits into the oral recap. There is no additional submission.

Can a retriever follow a proof when the statement stays fixed and the argument changes? Compare two proofs of the same statement with the same two candidates. If independent readers prefer opposite candidates, a model earns one success only when **both** rankings follow the switch. A tie fails. This tests a preference about methods. A test of help on a new problem needs a different experiment.

## Six Mondays, one weekly budget

P2 statistics 20 min · P3 Variatio 5 · P4 ML theory 25 · P5 Textor Minor 45. Main 95 min. One correction at most, up to 10 min. These are reference thinking times. Keep 70 ML minutes including at least 60 minutes of practice. A topic below replaces a context or a worked comparison within the designated problem. Project materials are provided examples, with no separate weekly quota.

| Edition | Focus in the existing slot | What the same work supports |
|---|---|---|
| 2026-12-28 | P2 observation unit and P4 visibility, as issued | A definition of method similarity and a worked annotation |
| 2027-01-04 | P2 sampling and disagreement, using a small anonymous table | Calibration before a larger pilot, including unresolved choices |
| 2027-01-11 | P4 normalized inner products, rankings and ties | A comparison of lexical, dependency and frozen-vector baselines |
| 2027-01-18 | P4 gradients of a temperature-scaled ranking loss | A shared proof encoder with padding and pooling controls |
| 2027-01-25 | P2 paired binary outcomes by family | A paired difference, uncertainty interval and power scenario |
| 2027-02-01 | P4 one best step versus distinct step matches | A falsifiable alignment experiment and a separate transfer test |

[Textor Minor](https://github.com/Evaristesgun/Textor_Minor) keeps its decoder-only implementation. P5 follows verified progress through normalization, residuals, the MLP, block causality, training, generation and reload. A proof encoder can read both ways within one proof. It masks padding in attention and pooling. Reuse tensor shapes and intervention logic, keep the two visibility rules separate. P4 remains self-contained even if the block is unfinished.

[Variatio](https://github.com/Evaristesgun/Variatio) keeps one maintenance check. Its analogy is the controlled change and the evaluation of what transfers. Similarity gives a candidate, while successful transfer requires a separate check on the target. Keep proof dependencies separate from similarity scores.

## A two-minute demonstration for discussion

Run `python3 demo.py` here with Python 3.9+ and the standard library. All examples are synthetic. No model, account or network is required.

1. For positive numbers with sum two, either complete a square or apply log concavity to bound the product. Candidate A also completes a square. B applies log concavity to three terms. The statement row repeats. The proof rows change from A to B. Shared words make this deliberately easy.
2. A single high-scoring step can look better than two useful steps. The example maximizes the sum of similarities above a threshold, subtracting the threshold per match and permitting unmatched steps. It never spends a step twice. This small exact routine has exponential cost in the number of candidate steps.
3. In an unrelated hypothetical example, 20 gains and 10 losses in 100 independent families give a ten-point difference and a two-sided exact McNemar p-value of about 0.099. The two queries in one group are paired components of **one** outcome.

## Reading by purpose

- For the annotation rule see [Lee et al., §3](https://aclanthology.org/2026.emnlp-main.2332/). Record the tool, construction and viewpoint. For cross-problem matches add the purpose and the limit of the analogy.
- For training read [MaRS](https://arxiv.org/abs/2612.33618) alongside [Sentence-BERT](https://aclanthology.org/D19-1410/). Keep an unchanged encoder as a control.
- For paired observations see [Miller, §§4–5](https://arxiv.org/abs/2411.00640). Split by family before mining triples.
- For alignment see [ASPIRE, §3.2](https://aclanthology.org/2022.naacl-main.331/). It matches scientific text. Applying this idea to proof steps is a research hypothesis.

AI-prepared study material. No completed student work, private corpus, meeting records or answer keys are included.
