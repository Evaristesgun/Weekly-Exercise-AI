# Weekly Mathematics and AI

**William Zhou · Mathematical derivations and NumPy experiments**

It's my study archive for number theory, probability, statistics, and machine learning. The first three weekly sets follow a seven-problem format: two in number theory, one in probability, two in statistics, and two in AI. The computational exercises connect model assumptions and mathematical analysis with parameter estimation, optimization, and evaluation.

## Table of Contents

|  | Questions | Implementation |
| --- | --- | --- |
| **Optimization** | [November 2, Problem 7](11-02-26.pdf): regularized logistic regression, gradient and Hessian derivations, existence of a minimizer, and a Lipschitz bound | [Notebook](11-02-26.ipynb): `loss_grad`, `grad_des`, and `Sgrad_des`; finite-difference and extreme-score checks |
| **Probability calibration** | [November 9, Problems 6–7](11-09-26.pdf): Gaussian classification with unequal covariances and confidence scaling | [Notebook](11-09-26.ipynb): `fit_gaussian`, `gaussian_score`, `scale_loss_grad`, `fit_scale`, and `calibration_bins` |
| **Multiclass classification** | [November 16, Problems 5–7](11-16-26.pdf) connects shared-covariance Gaussian posteriors to linear Softmax and examines uncertainty after model selection | [Notebook](11-16-26.ipynb) fits both classifiers, selects the Softmax penalty by validation log loss, and compares their predictions on the same test cases |
| **Next-token prediction and Sidon squares** | [November 23 worksheet](11-23-26.pdf) connects the Softmax gradient to token prediction and the character modulo 4 to sums of two squares | The [Textor Minor predictor](https://github.com/Evaristesgun/Textor_Minor/blob/dc22a7b4b58f0c10ec242fe68c7b897dbe032121/next_token.py) and [Variatio verifier](https://github.com/Evaristesgun/Variatio/blob/855123f58736d821daec06c6c2cc7fbcf81e4908/verifier.py) implement the two project exercises. |
| **Hidden-unit symmetry and greedy search** | [November 30 worksheet](11-30-26.pdf) studies hidden-unit swaps, cyclic differences, and a four-call search budget | [NumPy backpropagation](https://github.com/Evaristesgun/Textor_Minor/blob/4a1c02d4015882a099652a34125e2ae4926b9603/next_token.py) · [Greedy and exact Sidon-square search](https://github.com/Evaristesgun/Variatio/blob/5309aed1b3ced2e467f0427bd0cb445a2dd7624f/verifier.py) |

## November 30, 2026 · Hidden-unit symmetry and greedy search

### Textor Minor

Can two hidden units that start with the same weights learn different features? I showed that swapping two complete tanh units preserves the logits and exchanges the corresponding gradients. If the incoming weights, hidden biases, and outgoing weights all match, ordinary gradient descent keeps the units identical. A counterexample with one training example shows how different outgoing weights can separate the incoming weights on the very first update.

I derived the gradients of the mean cross-entropy with respect to both weight matrices and both bias vectors, then implemented them in NumPy as `tanh_loss_grad`. On the worksheet’s three-example batch, the mean loss was **0.7775990284**. All four gradient blocks agreed with centered finite differences to a maximum scaled error below **2 × 10⁻¹⁰**. At a hidden preactivation of 800, float64 tanh rounded to 1. The incoming weight and hidden bias then had zero gradient, while the output weights still had gradients of about +0.881 and −0.881.

[Derivation and test cases, P4–P5](11-30-26.pdf#page=5) · [Textor Minor implementation](https://github.com/Evaristesgun/Textor_Minor/blob/4a1c02d4015882a099652a34125e2ae4926b9603/next_token.py)

### Variatio and the search budget

I implemented an ascending greedy search for roots whose squares have distinct unordered pair sums, including self-pairs. A run on roots 1 through 30 also gives the greedy result for every smaller cutoff because each decision depends only on roots already accepted. At 30, **greedy kept 17 roots and exact backtracking found 18**. My corrections sheet records a maximizing set and the search time for every cutoff from 1 through 30, including **0.467 s** for the final exact search.

The worksheet also examines directed differences modulo 8 and the cost of stopping a randomized search at its first success. With 3 passing candidates among 12, sampled without replacement, a four-call budget gives a **41/55** chance of success and uses **589/220 ≈ 2.68 calls** on average.

The companion corrections also revisit the count of positive unordered square-sum representations and the token loss for three equal logits shifted by 10²⁰.

[Main worksheet, P1–P3](11-30-26.pdf) · [November 23 corrections and timing table](11-23-26%20correction.pdf) · [Variatio implementation](https://github.com/Evaristesgun/Variatio/blob/5309aed1b3ced2e467f0427bd0cb445a2dd7624f/verifier.py)

## November 23, 2026 · Corrections, the next token, and a verifier

1. **Corrections (C1–C7).** Seven variants revisit the November 16 exercises. They cover covariance between category shares, log loss at a boundary, paired classifier tests and validation bounds, flat directions in Softmax, joint and conditional likelihoods, numerical underflow, and convergence by summation by parts.
2. **The next token (P1, P2, P6(1), P7).** P1 studies the character modulo 4 and its Dirichlet convolution. The modeling exercises shift each sequence by one position to form the targets, compute mean token log loss, and derive the weight and intercept gradients. P7 compares two penalties by validation loss before scoring the selected fit on 16 independent Markov sequences. Each sequence supplies four predictions, so the 64 test losses are dependent within sequences.
3. **Sidon squares (V1–V2).** A set of squares is Sidon when every unordered pair, including a square paired with itself, has a distinct sum. The equality 1² + 7² = 5² + 5² shows why the verifier must store self-pairs. The equality 1² + 8² = 4² + 7² gives a collision with four distinct roots. V2 asks for a verifier that returns the colliding pairs and a backtracking search for the largest valid subset.

[Read the November 23 worksheet](11-23-26.pdf)

## November 16 experiment

**November 16, 2026 · How closely do Gaussian discriminant analysis and Softmax regression agree?**

I generated three Gaussian classes with a shared covariance matrix. Under this assumption, both models can represent the true class probabilities. I fit both models on the same 300 training cases, using the training means and standard deviations to scale every split. For Softmax, I ran 600 full-gradient updates at each of three penalties (0.001, 0.01, 0.1). The lowest mean log loss on 180 validation cases selected λ = 0.001. I then froze both fits and evaluated them on the same 2,000 fresh test cases.

| Model | Test error | Mean test log loss |
| --- | ---: | ---: |
| Gaussian discriminant analysis (GDA) | 22.30% | 0.538219 |
| Softmax regression (λ = 0.001) | 22.80% | 0.541029 |

Only GDA was wrong on 8 cases, and only Softmax was wrong on 18. GDA made 10 fewer errors overall, a **0.50 percentage-point** reduction. That falls below my practical threshold of **2 percentage points**.

The selected Softmax fit had a final training gradient norm of 2.29 × 10⁻¹⁰. On the independent test set, the 95% Hoeffding interval for its error rate was **19.76%–25.84%**, using a radius of √(ln(40) / (2 × 2,000)). Both fitted models can make errors even with accurate parameter estimates because the Gaussian classes overlap.

[November 16 notebook](11-16-26.ipynb) · [Worksheet, Problems 5–7](11-16-26.pdf)

## Weekly index

| Edition | Mathematical topics | Computational topics | Files |
| --- | --- | --- | --- |
| November 2, 2026 | Finite Euler-factor removal; weighted divisibility probabilities; binomial factorial moments; unbiased estimation versus maximum likelihood; Wilson intervals | Shared-covariance Gaussian discriminant analysis; regularized logistic regression; full-batch GD and mini-batch SGD | [PDF](11-02-26.pdf) · [Notebook](11-02-26.ipynb) |
| November 9, 2026 | Gcd averages and convolution; proper scoring rules; beta–Bernoulli prediction; exact paired comparisons of classifier errors | Class-specific covariance estimation and pooling; confidence scaling by convex one-dimensional optimization; calibration-bin summaries | [PDF](11-09-26.pdf) · [Notebook](11-09-26.ipynb) |
| November 16, 2026 | Coprime factorizations, boundary convergence of Dirichlet series, categorical covariance, predictive risk for unseen classes, and Hoeffding bounds after model selection | Shared-covariance Gaussian classification, stable Softmax cross-entropy, gradient checks, and validation-based penalty selection | [PDF](11-16-26.pdf) · [Notebook](11-16-26.ipynb) |
| November 23, 2026 | Correction problems C1–C7, the character modulo 4, and representations as sums of two squares | Next-token loss and gradient checks, validation-based penalty selection, and a Sidon-square verifier with backtracking search | [PDF](11-23-26.pdf) |
| November 30, 2026 | Directed differences modulo 8, sampling without replacement, and hidden-unit permutation symmetry | Analytic tanh gradients and saturation, ascending greedy Sidon-square search, and comparison with exact search | [PDF](11-30-26.pdf) · [Corrections to November 23](11-23-26%20correction.pdf) |
