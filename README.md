# Classifying two half-moons

I trained two models on 100 points and tested them on another 20. Logistic regression and a linear support vector machine each got **17 of 20** right. Both drew a straight line between the groups.

![Linear classifiers on the training and test sets](linear_classifiers.png)

A Gaussian kernel lets the boundary curve around the two groups. Increasing gamma makes the boundary more sensitive to individual points. The six plots below show how much the shape changes.

![Decision boundaries at six gamma settings](gamma_comparison.png)

## Changing the penalty

I kept gamma at 0.5 and changed C. With a higher C, the model gives more weight to training mistakes.

![Four settings of the SVM penalty](soft_margin.png)

[Open the notebook](Classification_and_kernel_methods.ipynb) in Jupyter with NumPy, scikit-learn, Matplotlib and ipywidgets. It generates the data with `make_moons`.

The first two figures come from the notebook outputs. The last one uses four settings from the interactive plot.

## Why this approach?

I started with two linear models to see which points a straight line misses. I verified both accuracy calculations against the fitted estimators and reconstructed the SVM weights and intercept from the support vectors.

## Run the notebook

Use Python 3.12 in a fresh virtual environment.

```sh
git clone https://github.com/aknurrk/Classification-and-Kernel-Methods.git
cd Classification-and-Kernel-Methods
python -m pip install jupyterlab numpy matplotlib scikit-learn ipywidgets
python -m jupyterlab "Classification_and_kernel_methods.ipynb"
```

Run all cells in sequence. The first comparison should print test accuracy of 0.85 for both classifiers. The later plots fit the 20 displayed points to illustrate how gamma and C change the curves. Use separate validation data to select either parameter.
