# ML Modeling 101: Principles & Practice

A series on the foundational ideas behind machine learning — how to think about problems, design experiments, and operate models in production. Each post focuses on a principle rather than a tool. Examples are drawn from credit risk and real-world classification and regression problems.

---

## Series: ML Modeling 101

| # | Post | What it covers |
|---|---|---|
| 0 | [The Philosophy of Modeling: A Controlled Approximation](blog/modeling-philosophy/) | Models don't need to be right — they need to be useful. Parsimony and three questions to answer before you start |
| 1 | [Problem Formulation: Getting the Question Right Before Choosing a Model](blog/problem-formulation/) | Translating a business problem into an ML problem. Target variable, unit of observation, horizon |
| 2 | [Data Understanding: How Your Data Was Born Matters](blog/data-understanding/) | Data Generating Process, population vs sample, EDA as hypothesis testing |
| 3 | [Feature Engineering: Where Domain Knowledge Becomes Signal](blog/feature-engineering-ml/) | Signal vs noise, transformation trade-offs, and leakage prevention — the most dangerous mistake in ML |
| 4 | [Experimental Design: The Split Determines the Conclusion](blog/experimental-design/) | Train/val/test roles, no peeking, cross-validation, temporal split |
| 5 | [Model Selection: No Free Lunch](blog/model-selection/) | No Free Lunch Theorem, inductive bias, bias-variance tradeoff |
| 6 | [Training & Optimization: Minimizing a Proxy of the Real Objective](blog/training-optimization/) | Loss functions, gradient descent, regularization as a prior belief |
| 7 | [Model Evaluation: Measure What You Actually Need to Optimize](blog/model-evaluation/) | Classification metrics, calibration, slice-based evaluation, metric hacking |
| 8 | [Hyperparameter Tuning: Searching with a Strategy](blog/hyperparameter-tuning/) | Grid search, random search, Bayesian optimization, overfitting hyperparameters |
| 9 | [Interpretability & Explainability: Models Must Be Trusted](blog/interpretability/) | SHAP, LIME, PDP/ICE, WoE scorecard, global vs local explanation |
| 10 | [Productionization & Monitoring: Models Decay Over Time](blog/productionization-monitoring/) | Training-serving skew, data drift vs concept drift, PSI, retraining strategy |
| 11 | [The Modeling Mindset: Synthesis](blog/modeling-mindset/) | Iterative process, every decision is a hypothesis, domain knowledge beats algorithms |

---

## caketool

The posts' ideas are built into [caketool](https://github.com/mazino2d/caketool), an
opinionated layer over the ML lifecycle: leakage-safe splits and preprocessing (posts 3–4),
task-aware evaluation (7), Optuna tuning (8), and reproducible runs, promotion gates and
drift monitoring for production (10). `pip install --pre caketool`, then
`caketool init && caketool train config.yaml`.

*The caketool API Reference is available at [API Reference](api/index.html).*
