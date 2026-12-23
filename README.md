# Classifying two half-moons

I trained two models on 100 points and tested them on another 20. Logistic regression and a linear support vector machine each got **17 of 20** right. Both drew a straight line between the groups.

![Linear classifiers on the training and test sets](linear_classifiers.png)

A Gaussian kernel lets the boundary curve around the two groups. Increasing gamma makes the boundary more sensitive to individual points. The six plots below show how much the shape changes.

![Decision boundaries at six gamma settings](gamma_comparison.png)

## Changing the penalty

I kept gamma at 0.5 and changed C. With a higher C, the model gives more weight to training mistakes.

![Four settings of the SVM penalty](soft_margin.png)

[Open the notebook](Classification_and_kernel_methods.ipynb) in Jupyter with NumPy, scikit-learn, Matplotlib and ipywidgets. It generates the data with `make_moons`. You can skip the JSON metadata repair cell.

The first two figures come from the notebook outputs. The last one uses four settings from the interactive plot.
