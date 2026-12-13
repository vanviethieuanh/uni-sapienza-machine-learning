---
title: "From Linear Classifiers to Learned Representations"
aliases:
  - Machine Learning Homework
---

# From Linear Classifiers to Learned Representations

**Machine Learning**  
**Instructor:** Dr. Federico Fusco  
**Deadline:** 15/12/2026

> When does a classifier fail because it has not been trained well, and when does it fail because its model class cannot express a suitable decision boundary?

You will implement logistic regression and a feed-forward neural network, compare them with a linear support-vector machine, and investigate the effect of adding nonlinear features by hand.

## 1. What you will submit

Submit a single ZIP archive on Google Classroom containing the following files.

- **Python code.** Implement logistic regression, the neural network, preprocessing, and the training loops yourself using NumPy. Compute the gradients yourself and use matplotlib for plots. For the linear SVM baseline, you may use `sklearn.svm.SVC(kernel="linear")`.
- **README.** Give the single command that reproduces your results (assuming `./data/` is present, or include `data/` in your ZIP). Record the package versions, machine information, run time, data files, and output locations. Fix and record all random seeds; list the Python packages needed to run your code.
- **Experimental results.** Save the numerical values behind the plots and tables for Section 5 in a machine-readable format. Include the validation results for every candidate so the reader can verify your model choices.
- **PDF report (4–6 pages).** Use the results table, decision boundaries, training curves, and implementation checks to answer the questions in Section 6. Figures and tables count toward the page limit. References and optional technical appendices may follow.

## 2. The supplied datasets

The `data/` folder contains `linear.npz`, `xor.npz`, and `circles.npz`. Each has 6,000 training examples, 2,000 validation examples, and 1,000 test examples. Every input has two real coordinates and every label is either 0 or 1. Use the supplied files for the required experiments.

### Loading the files

Run `python src/load_data.py` from the repository root to check the three archives. A direct NumPy load is also sufficient:

```python
import numpy as np

with np.load("data/xor.npz", allow_pickle=False) as data:
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]
```

Each `X_*` has shape `(n, 2)`, with one example per row; each `y_*` has shape `(n,)`. The test arrays have the analogous names `X_test` and `y_test`. The file `data/DATASET.md` describes the array format, and `data/manifest.json` records array shapes and checksums; `assets/dataset-preview.pdf` plots the raw training splits.

### Training-only preprocessing

For each dataset, compute the coordinate means $\mu_j$ and population standard deviations $s_j$ from the training split only, using `ddof=0`. Transform every split using

$$
u_j = \frac{x_j - \mu_j}{s_j}.
$$

Set $s_j = 1$ if it is zero. Keep these fitted values with the trained model so that predictions on new inputs and plotting grids use the same transformation. Do not standardize a constant bias coordinate: represent biases as separate parameters.

## 3. Models

In the experiments, you will use the following three models:

1. Logistic regression.
2. A feed-forward neural network with one hidden ReLU layer of $h$ nodes (with $\operatorname{ReLU}'(0)=0$) and a sigmoid output.
3. A linear soft-margin support-vector machine.

### Network initialization

For input dimension $d$ and hidden width $h$, reinitialize every $(h, \lambda)$ and seed from scratch with `rng = np.random.default_rng(seed)`. Draw the entries of $W^{(1)} \in \mathbb{R}^{h \times d}$ independently from $\mathcal{N}(0, 2/d)$, then those of $W^{(2)} \in \mathbb{R}^{1 \times h}$ independently from $\mathcal{N}(0, 1/h)$. These are variances; pass $2/d$ and $1/h$ as standard deviations. Set all biases to zero.

## 4. Implementation checks before experiments

Complete and report these checks before interpreting the fitted models.

1. Confirm the split shapes, finite input values, and labels in $\{0,1\}$. Check that the training features have mean approximately zero and standard deviation approximately one after preprocessing.
2. Check a few predictions by comparing vectorized evaluation with a separate evaluation on individual examples. Verify the shapes of every weight and bias gradient.

## 5. Required experiments

Use the supplied splits and the following fixed budgets. Training here means exactly 1,000 full-gradient updates, followed by evaluation of the last iterate; do not introduce early stopping or select an earlier checkpoint. Record the loss at initialization and at least every ten updates.

For logistic regression and the neural network, use mean binary cross-entropy (natural log) plus $\lambda$ times the sum of squared weights; leave biases unpenalized. The SVM uses its library parameter $C$.

| Model | Choices to compare | Learning rate | Initialization |
|---|---|---:|---|
| Logistic | $\lambda \in \{0, 10^{-3}, 10^{-2}\}$ | 0.1 | All parameters zero |
| ReLU network | $h \in \{2,16\}$; $\lambda \in \{0,10^{-3}\}$ | 0.05 | Seeds 0, 1, 2 (Section 3) |
| Linear SVM | $C \in \{0.1,1,10\}$ | Library solver | Deterministic baseline |

For each dataset, the network grid contains four $(h, \lambda)$ choices, each trained with three seeds. Keep the sample order fixed; full-gradient descent uses the entire training set in every update. If a run produces a nonfinite loss or gradient, stop it, retain the last valid diagnostics, and report the failure. A configuration is eligible for selection only if all its required runs finish; if none finish, report that no model was selected.

### 5.1 Experiment A: compare the model classes

1. Before training, state a short prediction about which of the three datasets an affine decision rule can represent well. Separate your prediction about the model class from any expectation about the optimizer.
2. Train every configuration in the table on each dataset, using standardized original inputs. Measure training and validation classification error throughout the run for the handwritten models. Also record their unregularized training and validation cross-entropy and their regularized training objective separately.
3. Choose the logistic $\lambda$ with the smallest final validation classification error. Break a tie by preferring the larger $\lambda$. Choose the SVM $C$ in the same way, breaking a tie by preferring the smaller $C$.
4. For the neural network, compute the mean final validation classification error over seeds 0, 1, 2 for each $(h, \lambda)$. Choose the configuration with the smallest mean error; break a tie by preferring smaller $h$, then larger $\lambda$. Keep all three trained runs of the chosen configuration. Do not select the most favourable seed.

All of these choices are made separately for each dataset, using no test results. Save the validation results for every candidate so that the selection can be verified. The selected network’s reported mean and sample standard deviation (`ddof=1`) measure sensitivity to initialization on a fixed dataset; they are not confidence intervals for performance on other training samples.

### 5.2 Experiment B: add nonlinear features explicitly

For the XOR and circles datasets, apply these feature maps to the raw coordinates:

$$
\phi_{\mathrm{xor}}(x) = (x_1, x_2, x_1x_2)^\top,
\qquad
\phi_{\mathrm{circles}}(x) = (x_1, x_2, x_1^2+x_2^2)^\top.
$$

Fit a new standardizer on the mapped training features and apply it unchanged to mapped validation and test features. Train logistic regression in these three-dimensional feature spaces using the same three $\lambda$ choices, learning rate, update budget, and selection rule as above. These are additional prescribed model families, not features chosen by looking at the test split.

Compare their boundaries in the original two-dimensional input plane with those of logistic regression on the original inputs and the selected network. Explain why a model that is linear in $\phi(x)$ can have a nonlinear boundary as a function of $x$. You do not need to train the SVM or the network on the mapped features.

### 5.3 Experiment C: inspect training and held-out performance

After freezing all choices, evaluate the selected models on their test splits. Do not refit using the validation data: retaining the original training set makes the final results directly comparable with your recorded training curves.

For any split $S$ with $m$ examples, classification error is

$$
E_S = \frac{1}{m}\sum_{i \in S} \mathbf{1}\{\hat{y}_i \ne y_i\},
\qquad
\mathrm{accuracy} = 1 - E_S.
$$

Predict $\hat{y}_i = \mathbf{1}\{\hat{p}_i \ge 1/2\}$ (and use `SVC.predict` for the SVM). For logistic regression and the neural network, also report the mean binary cross-entropy on each split, without the weight penalty, in your saved results (and test cross-entropy in the Section 6 table). The SVM produces scores rather than probabilities, so report its classification error and leave its cross-entropy fields blank. Raw logistic and hinge objectives have different meanings and scales; use the common classification error to compare predictive performance across model families.

For one noisy dataset (XOR or circles) chosen before viewing test results, plot the regularized training objective, unregularized validation cross-entropy, training classification error, and validation classification error over updates for the selected logistic model and the selected network configuration. Plot the three network seeds separately or show their mean with a clearly defined spread. Explain whether decreasing the optimized objective necessarily decreases classification error at every step.

The two handwritten models use the same number of full passes through the data, but their per-pass costs differ with the number of parameters. Report wall-clock training time on the same machine and say whether diagnostic evaluations are included. Do not interpret the library SVM’s time as a direct comparison of the two handwritten gradient-descent implementations.

## 6. Required plots, report, and reproducibility

Organize the report around the central question rather than as a listing of code. Include the following evidence; multi-panel figures can keep the report within the page limit.

1. **One compact results table.** For each dataset and selected model (including mapped-feature logistic regression), give the selected hyperparameters, training/validation/test classification errors, probability-model test cross-entropy, and training time. For networks report mean and standard deviation over the three fixed seeds. State clearly whether values are errors or accuracies.
2. **Decision regions and boundaries.** For every dataset, show logistic regression, the SVM, and the network in the original input plane on a 2D prediction grid (a constant classifier has no boundary curve in view). For the two nonlinear tasks also show mapped-feature logistic regression. Use training observations as the plotted points, common axis limits within each dataset, and a consistent colour convention. For a network boundary display seed zero from the selected configuration and identify the seed; do not choose the most attractive boundary after inspecting the test set.
3. **Training curves.** Include the curves from Experiment C. Distinguish the training objective from predictive metrics and from the unregularized validation loss.
4. **Implementation evidence.** Summarize the checks from Section 4. A screenshot of code is not a substitute for a stated result.

Address these questions using specific figures or table entries:

- Which observed failures are consistent with limitations of affine decision boundaries? Which may instead reflect optimization, regularization, or limited data?
- Does adding hidden units improve training error, test error, or both? What does variability across initialization seeds tell you, and what does it not establish?
- How do the handcrafted features change the comparison with the network? What prior information about the data is encoded in each supplied map?
- How do deliberate label noise and the finite validation/test sample sizes affect your interpretation? Would zero training error alone establish that a model is preferable?
- Which convergence conclusions from convex optimization could be justified for logistic regression under their assumptions, and why do those conclusions not automatically transfer to the full neural-network objective? In particular, do not assume that unregularized logistic regression on separable data has a finite minimizer.

Your README must list the reproduction command, package versions, machine information, run time, data files, seeds, and the location of the outputs. Save the numerical results used in your plots and tables in a machine-readable format. A reader should be able to rerun the complete experiment without manually editing the code or choosing models interactively.
