# Task 5: Decision Trees and Random Forests

This project compares a single decision tree with a random forest for binary
classification using scikit-learn's built-in Wisconsin Diagnostic Breast
Cancer dataset (569 samples, 30 numeric features).

The supplied `heart_disease.csv` is also checked when the script runs, but it
is not used for training: inspection found 103 identical feature vectors
associated with conflicting target labels. That makes its labels unreliable
for an honest model comparison. Verify its source and row/label alignment
before using it.

## Run

From this directory, install the dependencies and run the script:

```bash
python -m pip install -r requirements.txt
python decision_tree_random_forest.py
```

The script creates a stratified 80/20 train/test split. A five-fold stratified
cross-validation grid search chooses the decision tree's `max_depth` and
`min_samples_leaf` using only the training portion. A 300-tree random forest
provides an ensemble comparison. The held-out test set is used only for the
final model metrics.

Tree models do not require feature scaling. The built-in dataset target is
binary (`0` = malignant, `1` = benign). This is an educational example, not a
medical diagnostic tool.

## Outputs

Running the script creates `outputs/` with:

- `decision_tree.png` — selected tree, rendered to its first four levels for
  readability.
- `tree_depth_analysis.png` — training and validation scores across tree
  depths, illustrating overfitting.
- `feature_importance.png` and `feature_importance.csv` — random forest
  impurity-based feature importance.
- `model_comparison.csv` — train, test, and cross-validation accuracy.
- `test_metrics.csv` — held-out accuracy, precision, recall, and F1 score.

The program also prints classification reports and confusion matrices.
Feature importance describes how the fitted model used features; it does not
show that a feature causes heart disease, and impurity-based importance can
favor features with more possible split points.

## Interview questions

1. **How does a decision tree work?** It repeatedly splits the data using
   feature-based rules. A prediction follows the rules from the root to a
   leaf, whose class is the predicted output.
2. **What are entropy and information gain?** Entropy measures class
   impurity, `-sum(p * log2(p))`. Information gain is the parent entropy
   minus the weighted entropy of the child nodes; a tree can choose splits
   that reduce impurity.
3. **How is a random forest better than a single tree?** It averages votes
   from many trees trained on bootstrap samples and randomized feature
   subsets. This often reduces variance and overfitting, though it can be
   less interpretable and is not guaranteed to be more accurate on every
   dataset.
4. **What is overfitting and how can it be prevented?** Overfitting occurs
   when a model fits training-specific patterns and generalizes poorly.
   Limit tree depth, increase minimum leaf size, prune, and use
   cross-validation to select model settings.
5. **What is bagging?** Bootstrap aggregating trains models on samples drawn
   with replacement and combines their predictions. It reduces variance;
   random forests add feature subsampling at splits.
6. **How do you visualize a decision tree?** Use scikit-learn's `plot_tree`
   (or export Graphviz with `export_graphviz`) to display split rules,
   samples, and predicted classes. This project uses `plot_tree`.
7. **How do you interpret feature importance?** Larger importance means a
   feature contributed more to the model's chosen impurity reductions.
   Importance is model-dependent, can be biased toward high-cardinality
   features, and should not be interpreted as causal evidence.
8. **What are the pros and cons of random forests?** They handle nonlinear
   relationships, need little preprocessing, and are generally robust.
   They use more memory and compute, are less transparent than a single
   tree, and their feature importances can be misleading.
