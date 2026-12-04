# Classification and Kernel Methods

**How does a nonlinear kernel help a classifier learn patterns that a straight decision boundary cannot capture?**

This project explores binary classification on the two-moons dataset, comparing logistic regression and support vector machines (SVMs). Beyond fitting models, I investigate the mathematical formulation of SVMs, reconstruct model weights from dual coefficients, and visualize how kernel and regularization parameters change decision boundaries.

## Dataset

The synthetic two-moons dataset consists of two interleaving semicircles. Its nonlinear structure makes it useful for studying the limitations of linear classifiers.

| Setting | Value |
| --- | --- |
| Training samples | 100 |
| Test samples | 20 |
| Features | 2 |
| Class labels | −1, +1 |
| Noise | 0.1 |
| Random seed | 0 |

<p align="center">
  <img src=<img width="598" height="455" alt="two_moons" src="https://github.com/user-attachments/assets/5b7ea720-c92a-46c1-880a-795efd5ca229" />
 alt="Two-moons training dataset" width="550">
</p>

## 1. Logistic regression vs. linear SVM

Both models are trained on the training data using scikit-learn. I implement a prediction function directly from the model weights and intercept, using the sign of the linear decision score. I also calculate accuracy using the sign of the geometric margin.

![Logistic regression and linear SVM on training and test data](<img width="1238" height="1036" alt="linear_classifiers" src="https://github.com/user-attachments/assets/e6f20dcb-7957-4831-abf9-547ed5a6aacf" />
)

The plots show predicted class labels and the fitted linear decision boundaries.

| Model | Training accuracy | Test accuracy |
| --- | ---: | ---: |
| Logistic regression | 86% | 85% |
| Linear SVM | 87% | 85% |

Both models achieve similar accuracy, but a straight boundary cannot fully separate the curved classes.

*The linear SVM scores above were recalculated from its fitted model: the original notebook's accuracy calls mistakenly use the logistic regression coefficients. With only 20 test samples, these scores are illustrative rather than a robust estimate of generalization.*

## 2. Understanding the SVM dual formulation

I reconstruct the linear SVM weight vector from the dual coefficients and compare it with the scikit-learn implementation:

$$
w = \sum_{i=1}^{n} \alpha_i y_i x_i
$$

| Method | First coefficient | Second coefficient |
| --- | ---: | ---: |
| scikit-learn | 0.749861 | −2.442620 |
| Dual formulation | 0.749861 | −2.442620 |

The reconstructed weights agree with the library's fitted coefficients. The notebook also explores how the choice of support vector affects the intercept. For a soft-margin SVM, the intercept formula should use support vectors satisfying $0 < \alpha_i < C$, rather than averaging indiscriminately over all support vectors.

## 3. Gaussian (RBF) kernel SVM

To capture nonlinear relationships, I implement the Gaussian kernel and reconstruct the kernel SVM decision function from the dual coefficients:

$$
K(x,z) = \exp(-\gamma\lVert x-z\rVert_2^2)
$$

$$
f(x) = \sum_{i=1}^{n}\alpha_i y_i K(x_i,x) + b
$$

### Effect of gamma

With the penalty parameter fixed at $C=200$, I compare six gamma values: 0.2, 0.5, 1, 2, 5 and 10.

![Gaussian kernel SVM decision boundaries for six gamma values](<img width="1176" height="1421" alt="gamma_comparison" src="https://github.com/user-attachments/assets/cab5c6a9-1205-4390-a776-2165a83c9f14" />
)

- **Small gamma:** broader influence of individual observations and smoother decision boundaries.
- **Large gamma:** more localized influence and more flexible decision boundaries, with a greater risk of overfitting.

In these plots, the solid red line represents the decision boundary, dashed lines represent margins at decision scores of −1 and +1, and red circles identify support vectors. Shaded areas indicate the sign and magnitude of the decision score, not calibrated class probabilities.

## 4. Soft-margin regularization

The SVM penalty parameter $C$ controls the trade-off between margin size and violations of the margin constraints. With gamma fixed at 0.5, the notebook uses an interactive slider to explore values of $C$ from 1 to 50.

![Soft-margin SVM with C equal to 1, 10, 25 and 50](<img width="1384" height="1154" alt="soft_margin" src="https://github.com/user-attachments/assets/649e2074-42c1-49b3-b2c3-40ca19464679" />
)

A smaller $C$ permits more margin violations, while a larger $C$ places a higher penalty on them. Increasing $C$ can lead to a more complex fitted boundary; the best value should be selected using validation data rather than visual inspection alone.

## Key takeaways

- Linear classifiers provide a useful baseline but cannot fully capture the two-moons structure.
- Gaussian kernels allow SVMs to represent nonlinear decision boundaries.
- The dual formulation connects optimization theory with practical machine learning implementations.
- Kernel bandwidth and regularization affect model complexity and should be tuned using independent validation data.

## Experimental scope

The notebook is an exploratory study of classifier geometry, not a benchmark of generalization performance. The nonlinear and regularization visualizations fit SVMs directly to the 20-point test dataset for illustration. They therefore do not provide independent test performance or establish an optimal hyperparameter setting. A stronger evaluation would use cross-validation on training data and a separate final test set.

## Tools and reproducibility

**Python** · NumPy · scikit-learn · Matplotlib · ipywidgets · Jupyter Notebook

Install the dependencies:

```bash
pip install numpy scikit-learn matplotlib ipywidgets notebook
```

Open the [project notebook](./Classification%20and%20kernel%20methods.ipynb) in Jupyter and run the modeling cells in order. The JSON metadata repair cell is not part of the modeling workflow and can be skipped.

The dataset is generated programmatically with `make_moons`, so no external data is required. Interactive controls are available in Jupyter; the static figures in this README can be viewed directly on GitHub.

The dataset, linear classifier and gamma figures come from the saved notebook outputs (grouped into panels where appropriate). The soft-margin figure was recreated from the notebook's original plotting function using four slider settings.
