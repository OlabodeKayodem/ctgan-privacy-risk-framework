# Quantifying Privacy Risk in Synthetic Tabular Data

![Built with Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Research](https://img.shields.io/badge/Research-Synthetic%20Data-blueviolet)

**An empirical framework for quantifying privacy risks and evaluating the analytical utility of synthetic tabular data using Conditional Tabular Generative Adversarial Networks (CTGAN).**

Developed as part of my **Master of Information Technology (MIT) dissertation at Miva Open University (2026).**

> Synthetic data is often shared as if it were automatically safe. This framework challenges that assumption by evaluating two critical dimensions: how useful synthetic data is for analytical tasks and how much information it may reveal about the real records used to generate it.

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Research Motivation](#2-research-motivation)
- [3. Project Objectives](#3-project-objectives)
- [4. Key Features](#4-key-features)
- [5. Evaluation Framework](#5-evaluation-framework)
- [6. Privacy Risk Assessment](#6-privacy-risk-assessment)
- [7. Membership Inference Attack Methodology](#7-membership-inference-attack-methodology)
- [8. Technology Stack](#8-technology-stack)
- [9. Quick Start](#9-quick-start)
- [10. Application Workflow](#10-application-workflow)
- [11. Configuration and Experimental Settings](#11-configuration-and-experimental-settings)
- [12. Understanding the Results](#12-understanding-the-results)
- [13. Experimental Results and Framework Validation](#13-experimental-results-and-framework-validation)
- [14. Reproducing the Adult and FIFA Experiments](#14-reproducing-the-adult-and-fifa-experiments)
- [15. Testing](#15-testing)
- [16. Project Structure](#16-project-structure)
- [17. Limitations](#17-limitations)
- [18. Research Contributions](#18-research-contributions)
- [19. References and Further Reading](#19-references-and-further-reading)
- [20. Author](#20-author)
- [21. Citation](#21-citation)
- [22. License](#22-license)

---

## 1. Overview

**Quantifying Privacy Risk in Synthetic Tabular Data** is a research-driven software framework developed to empirically investigate the privacy–utility trade-off in synthetic tabular data generation.

The framework uses Conditional Tabular Generative Adversarial Networks (CTGAN) to generate synthetic datasets and evaluates their performance across four principal dimensions:

1. Statistical Fidelity
2. Data Quality
3. Predictive Utility
4. Privacy Risk

It also implements a distance-based Membership Inference Attack (MIA) to investigate whether an adversary can determine if specific real records were included in the training dataset used to generate synthetic data.

Unlike approaches that assess synthetic data exclusively through statistical similarity, this framework integrates utility evaluation with empirical privacy testing.

The application also incorporates reference generators, confidence intervals, reproducibility controls, and an automated release decision mechanism.

### Project Information

| Attribute | Description |
|---|---|
| Project Title | Quantifying Privacy Risk in Synthetic Tabular Data |
| Research Area | Privacy-Preserving Artificial Intelligence |
| Research Focus | Synthetic Data Privacy and Utility Evaluation |
| Primary Generative Model | Conditional Tabular GAN (CTGAN) |
| Privacy Assessment | Membership Inference Attack (MIA) |
| Evaluation Approach | Empirical and Experimental |
| Application Framework | Streamlit |
| Programming Language | Python |
| Academic Programme | Master of Information Technology (MIT) |
| Institution | Miva Open University |
| Year | 2026 |

---

## 2. Research Motivation

Organisations increasingly adopt synthetic data as an alternative to sharing sensitive real-world datasets.

Synthetic data can support:

- Data sharing and collaboration.
- Machine learning development.
- Software testing and development.
- Data analytics and business intelligence.
- Research and experimentation.
- Privacy-conscious data access.

However, synthetic data is not automatically privacy-preserving.

Generative models may memorise information from their training datasets, potentially allowing an attacker to infer whether particular records were included in the original training data.

This introduces an important research problem involving two competing objectives.

### Data Utility

Does the synthetic dataset preserve the statistical properties, relationships, and predictive usefulness of the original dataset?

### Data Privacy

Can an adversary infer sensitive information about individuals whose records were used to train the generative model?

These objectives can conflict.

A generator that memorises its training records may achieve high utility while exposing sensitive information. Conversely, a generator that produces data independently of the original dataset may provide stronger privacy but little analytical value.

Therefore, evaluating only statistical fidelity or only privacy risk can produce misleading conclusions.

This project addresses the problem by developing an empirical framework that evaluates both dimensions using consistent evaluation procedures and reference generators.

---

## 3. Project Objectives

The primary objective is to develop and evaluate a framework for quantifying privacy risks in synthetic tabular data while measuring its analytical utility.

The specific objectives are to:

1. Generate synthetic tabular datasets using CTGAN.
2. Evaluate the statistical fidelity of synthetic data against original datasets.
3. Assess data quality through column distributions and relationships.
4. Measure predictive utility using machine learning models trained on real and synthetic datasets.
5. Implement a distance-based membership inference attack to investigate potential training-data leakage.
6. Quantify privacy risks using attack advantage, confidence intervals, DCR, and NNDR.
7. Establish reference generators representing different privacy and utility behaviours.
8. Develop a composite evaluation mechanism for assessing the privacy–utility trade-off.
9. Introduce a release decision rule based on independent utility and privacy requirements.
10. Generate reproducible evaluation reports containing experimental settings, methodology, software versions, and results.

---

## 4. Key Features

The framework provides an end-to-end environment for evaluating synthetic tabular data.

### Synthetic Data Generation

- Generate synthetic datasets using CTGAN.
- Configure model training parameters.
- Support external synthetic dataset uploads.
- Preserve training configurations and random seeds.
- Record training loss curves and software versions.

### Statistical and Data Quality Evaluation

- Evaluate numerical and categorical distributions.
- Measure statistical fidelity.
- Calculate Column Shapes.
- Calculate Column Pair Trends.
- Examine relationships between variables.

### Predictive Utility Evaluation

- Compare models trained on real and synthetic datasets.
- Evaluate performance on common real test records.
- Support classification and regression tasks.
- Assess prediction agreement.
- Compare results against reference generators.

### Privacy Risk Evaluation

- Implement membership inference attacks.
- Calculate Gower distance.
- Measure Distance to Closest Record (DCR).
- Measure Nearest Neighbour Distance Ratio (NNDR).
- Calculate attack advantage.
- Generate ROC curves and confusion matrices.
- Estimate confidence intervals using bootstrap resampling.

### Reference Generator Evaluation

The framework evaluates reference generators to establish comparison points.

These include:

- Independent Marginals: A reference generator representing independent sampling without learning relationships between variables.
- Member Copies: A reference generator that reproduces training members.

### Reporting and Reproducibility

- Centralised experimental configuration.
- Saved preprocessing information.
- Reproducibility checks.
- Software version tracking.
- Automated evaluation reports.
- Dashboard-based release decisions.

---

## 5. Evaluation Framework

The framework evaluates synthetic data across four principal dimensions.

### 5.1 Statistical Fidelity

**Research question:** Do the statistical distributions of synthetic data resemble those of the original dataset?

Statistical fidelity evaluates how closely the generated data approximates the original data at the individual-column level.

The framework uses:

| Metric | Purpose |
|---|---|
| Kolmogorov–Smirnov (KS) Statistic | Measures differences between numerical distributions. |
| Wasserstein Distance | Measures distributional differences between real and synthetic numerical values. |
| Total Variation Distance | Measures differences between categorical probability distributions. |
| Chi-Square Test | Provides additional statistical evidence about categorical distributions. |

The statistical fidelity score combines:

- One minus the KS statistic.
- One minus the normalised Wasserstein distance.
- One minus the total variation distance for categorical columns.

Chi-square p-values are displayed separately and are not treated as fidelity scores.

### 5.2 Data Quality

**Research question:** Does synthetic data preserve the distributions and relationships between variables?

The framework evaluates data quality using two principal measures.

**A. Column Shapes**

Column Shapes measures the similarity between individual real and synthetic column distributions.

- Numerical columns: `1 − KS statistic`.
- Categorical columns: `1 − Total Variation Distance`.

**B. Column Pair Trends**

Column Pair Trends evaluates whether relationships between pairs of variables are preserved.

- Numerical–numerical pairs: Correlation similarity.
- Pairs involving categorical columns: Contingency similarity.

The framework calculates these measures directly and reports results for individual columns and column pairs.

### 5.3 Predictive Utility

**Research question:** Can models trained on synthetic data perform similarly to models trained on real data?

Predictive utility uses a Train-on-Real versus Train-on-Synthetic evaluation approach.

Two model training scenarios are compared:

1. Train a machine learning model using the original real dataset.
2. Train an equivalent model using the synthetic dataset.

Both models are evaluated against the same real test records.

The framework supports:

- Logistic Regression.
- Linear Regression.
- Random Forest.
- XGBoost.

The predictive utility score is calculated as:

`Predictive Utility = 1 − Average Absolute Performance Gap`

The evaluation is repeated using the configured number of repetitions.

### 5.4 Privacy Risk

**Research question:** Can an attacker determine whether a particular real record was used to train the synthetic data generator?

Privacy evaluation incorporates:

- Membership Inference Attack (MIA).
- Attack Advantage.
- ROC-AUC.
- True Positive Rate (TPR).
- False Positive Rate (FPR).
- Distance to Closest Record (DCR).
- Nearest Neighbour Distance Ratio (NNDR).
- Exact Match Rate.
- Bootstrap Confidence Intervals.

These measurements provide complementary evidence about potential information leakage.

---

## 6. Privacy Risk Assessment

The framework uses a distance-based privacy evaluation approach.

### 6.1 Distance to Closest Record (DCR)

DCR measures the distance between a real record and its nearest synthetic record.

The framework calculates distances separately for members and non-members.

A substantially smaller distance for members may indicate that the synthetic dataset contains records that are unusually close to its training data.

### 6.2 Nearest Neighbour Distance Ratio (NNDR)

NNDR examines the relative distance between the closest and second-closest synthetic records for a real record.

It provides additional information about the uniqueness and proximity of records in the synthetic dataset.

### 6.3 Exact Match Rate

The exact match rate measures how frequently real records have identical counterparts in the synthetic dataset.

A higher exact match rate among members than non-members may indicate direct reproduction of training records.

### 6.4 Attack Advantage

The principal attack metric is:

`Attack Advantage = TPR − FPR`

Where:

- TPR = True Positive Rate.
- FPR = False Positive Rate.

Attack advantage measures how much better the attacker performs than random guessing under this metric.

### 6.5 Privacy Preservation Score

The framework calculates:

`Privacy Preservation Score = 1 − max(0, Attack Advantage)`

The resulting score is bounded between 0 and 1 when the attack advantage is within its theoretical range.

### 6.6 Privacy Risk Classification

| Risk Level | Attack Advantage |
|---|---|
| LOW | Below 0.05 |
| MODERATE | 0.05 to below 0.20 |
| HIGH | 0.20 or higher |

These thresholds are conventions adopted for this empirical study. They are not universal privacy standards.

---

## 7. Membership Inference Attack Methodology

The framework implements a distance-based Membership Inference Attack (MIA).

The attack is designed as an interpretable decision rule rather than a separately trained inference model.

### Step 1: Dataset Splitting

The original dataset is divided into two groups:

- **Members:** Records used to train the synthetic data generator.
- **Non-members:** Records held out and never used to train the generator.

Identical rows are kept on the same side of the split to prevent identical records from appearing in both groups.

### Step 2: Distance Calculation

For each real record, the framework identifies its nearest synthetic record using Gower distance.

Gower distance supports mixed numerical and categorical data.

The contributions are calculated as follows:

**Numerical variables:**

`Distance = |a − b| / Column Range`

**Categorical variables:**

- 0 when the values are identical.
- 1 when the values are different.

The contributions are averaged across the evaluated columns.

Members and non-members are evaluated using the same coordinate system.

### Step 3: Attack Scoring

The attacker uses negative distance as the membership score:

`Attack Score = − Distance`

A record closer to the synthetic dataset receives a higher score and is considered more likely to have been included in the generator's training data.

### Step 4: Threshold Calibration

The framework divides the records into two subsets.

- One half is used to select the threshold that maximises `TPR − FPR`.
- The remaining half is reserved for evaluating the attack.

This prevents the evaluation subset from being used to select the attack threshold.

### Step 5: Attack Evaluation

The selected threshold is applied to the evaluation subset.

The framework calculates:

- True Positive Rate.
- False Positive Rate.
- Attack Advantage.
- ROC-AUC.
- Confusion Matrix.
- Confidence Intervals.

### Step 6: Bootstrap Confidence Intervals

Bootstrap resampling is used to estimate a 95% confidence interval for attack advantage.

The report also indicates whether the observed attack performance is statistically distinguishable from guessing.

### Step 7: Privacy Risk Classification

The resulting attack advantage is interpreted using the configured LOW, MODERATE, and HIGH risk thresholds.

---

## 8. Technology Stack

The project combines machine learning, statistical evaluation, privacy assessment, and interactive application development.

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Application Framework | Streamlit |
| Synthetic Data Generation | CTGAN |
| Synthetic Data Evaluation | SDMetrics |
| Deep Learning | PyTorch |
| Machine Learning | Scikit-learn, XGBoost |
| Statistical Analysis | SciPy, NumPy, Pandas |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Plotly |
| Privacy Evaluation | Gower Distance, Membership Inference Attack |
| Testing | Python unittest / project test modules |
| Development Environment | Jupyter Notebook, Visual Studio Code |
| Version Control | Git and GitHub |

### Important Resources

- [CTGAN Official Repository](https://github.com/sdv-dev/CTGAN)
- [CTGAN Research Paper](https://proceedings.neurips.cc/paper_files/paper/2019/hash/254ed7d2de3b23ab10936522dd547b78-Abstract.html)
- [SDMetrics Documentation](https://docs.sdv.dev/sdmetrics)
- [SDMetrics Quality Metrics](https://docs.sdv.dev/sdmetrics/data-metrics/quality)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [PyTorch Documentation](https://docs.pytorch.org/docs/stable/index.html)
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 9. Quick Start

### Prerequisites

Before installing the application, ensure that you have:

- Python 3.10 or newer.
- Git.
- Pip.
- A compatible environment for installing the packages listed in `requirements.txt`.

### 9.1 Clone the Repository

```bash
git clone https://github.com/OlabodeKayodem/ctgan-privacy-risk-framework.git

cd ctgan-privacy-risk-framework
```

### 9.2 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 9.3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 9.4 Launch the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

### 9.5 Optional Dependency

SDMetrics is optional and is used to cross-check the framework's internally implemented quality metrics.

Install it using:

```bash
pip install sdmetrics
```

Official installation guide:

https://docs.sdv.dev/sdmetrics/getting-started/installation

### Data and Runtime Directories

Datasets are not committed to the repository.

The following directories are created during runtime and excluded through Git ignore rules:

- `data/`
- `models/`
- `results/`

---

## 10. Application Workflow

The application is organised into sequential pages, from dataset upload to evaluation report generation.

| Page | Functionality | Behaviour and Safeguards |
|---|---|---|
| Home | Displays project overview and workflow progress. | Status is read from saved files and remains accurate after browser refreshes. |
| 1. Upload | Upload a CSV dataset. | A new upload clears results associated with an earlier dataset. Navigating between pages does not erase saved work. |
| 2. Preprocessing | Configure categorical columns and missing-value treatment. | Automatic suggestions display their underlying rules. Data changes are recorded in a preprocessing log. Additional missing-value markers, such as `?`, are applied only when specified. |
| 3. Train CTGAN | Configure epochs, batch size, embedding size, and holdout settings. | The holdout split and seed are saved. Batch size is validated. Model settings, training loss curves, and library versions are recorded. |
| 4. Generate | Generate synthetic data using CTGAN or upload an external synthetic CSV. | Reproducibility checks evaluate whether the same seed produces the same data on the current machine. Uploaded files are schema-checked, and their privacy-test split is labelled as a proxy. |
| 5. Utility | Select a prediction target and execute utility evaluation. | Column-level and column-pair results are displayed. Models are tested on held-out records, model settings are disclosed, and reference generators are evaluated alongside the synthetic data. |
| 6. Privacy | Execute the membership inference attack. | Displays distance histograms, ROC curve, confusion matrix, DCR, NNDR, member/non-member comparisons, and reference-generator results. |
| 7. Dashboard | Review evaluation outcomes and the release decision. | Prevents combining results calculated from different synthetic datasets. Missing results are never silently replaced with zero. |
| 8. Report | Download the complete evaluation report. | Reports are generated from saved results and include methodology, settings, software versions, and experimental findings. |

### Release Decision Rule

The framework recommends release only when all three conditions are satisfied:

1. Composite utility score is at least 80%.
2. Privacy preservation score is at least 80%.
3. Privacy risk classification is not HIGH.

A high utility score cannot compensate for a failing privacy result.

---

## 11. Configuration and Experimental Settings

The framework centralises thresholds, weights, and random seeds in:

`utils/config.py`

Changes to configuration values are reflected in the application, exported report, and `docs/METHODOLOGY.md`.

| Configuration | Default | Description |
|---|---:|---|
| `RANDOM_SEED` | 42 | Seed for data splitting, sampling, and resampling. |
| `MIA_CALIBRATION_FRACTION` | 0.50 | Fraction of records used only to select the attack threshold. |
| `MIA_BOOTSTRAPS` | 1000 | Number of bootstrap resamples for confidence intervals. |
| `CONFIDENCE_LEVEL` | 0.95 | Confidence interval level. |
| `MIA_MAX_RECORDS_PER_GROUP` | 5000 | Maximum number of records per group to bound runtime. The actual number used is printed. |
| `RISK_MODERATE_ADVANTAGE` | 0.05 | Moderate privacy-risk threshold. |
| `RISK_HIGH_ADVANTAGE` | 0.20 | High privacy-risk threshold. |
| `WEIGHT_QUALITY` | 0.40 | Weight assigned to data quality. |
| `WEIGHT_PREDICTIVE` | 0.30 | Weight assigned to predictive utility. |
| `WEIGHT_STATISTICAL` | 0.30 | Weight assigned to statistical fidelity. |
| `PREDICTIVE_REPEATS` | 3 | Number of evaluation repetitions averaged for predictive utility. |
| `PAIR_TREND_BINS` | 10 | Number of bins for numerical columns in mixed column pairs. |
| `SDMETRICS_TOLERANCE` | 0.02 | Largest difference between framework and library quality scores treated as agreement. |
| `RELEASE_MIN_UTILITY` | 0.80 | Minimum utility score for release recommendation. |
| `RELEASE_MIN_PRIVACY` | 0.80 | Minimum privacy preservation score for release recommendation. |

If a utility component is skipped, its weight is removed and the remaining weights are rescaled.

---

## 12. Understanding the Results

The following table provides guidance for interpreting the principal evaluation outputs.

| Evaluation Result | Healthy Indication | Warning Sign |
|---|---|---|
| Attack Advantage (TPR − FPR) | Close to 0, with a confidence interval that includes 0. | At least 0.05 (MODERATE) or at least 0.20 (HIGH). |
| ROC-AUC | Close to 0.5. | Well above 0.5, with an interval that excludes 0.5. |
| Median DCR, Members / Non-members | Ratio close to 1. | Ratio well below 1, indicating that members are closer to synthetic records. |
| Members Closer than Holdout Median | Approximately 50%. | Substantially above 50%. |
| Exact Match Rate | Near 0 for both groups. | Higher for members than non-members, suggesting record copying. |
| Column Pair Trends | Clearly above the independent-marginals baseline. | At or near that baseline, suggesting that relationships were not learned. |
| Prediction Agreement | High, but below 100%. | Low, indicating that the synthetic-trained model behaves differently. |

Perfect prediction agreement is not expected, even from a strong generator. Models trained on different samples of the same underlying data can disagree on some records.

---

## 13. Experimental Results and Framework Validation

### 13.1 Framework Validation

Before applying the framework to real datasets, its metrics and attack logic were tested using simulated datasets with known properties.

The validation experiments examined whether the framework could correctly distinguish between:

- Synthetic data generated independently without training-data leakage.
- Synthetic data that leaks training members.
- Synthetic data consisting of exact copies of members.
- Synthetic data consisting of copies of held-out records.

### 13.2 Membership Inference Attack Validation

| Synthetic Data Scenario | Attack Advantage | Observed Risk |
|---|---|---|
| Independent draw (no leakage) | Approximately 0.01; confidence interval includes 0. | LOW |
| Synthetic data that leaks members | Approximately 0.47. | HIGH |
| Exact copies of members | Approximately 0.76, with a high exact-match rate. | HIGH |
| Copies of held-out records (control) | 0; attack reversed, with AUC approximately 0.11. | LOW; no false alarm |

These experiments demonstrate the framework's ability to distinguish different leakage scenarios under the tested conditions.

### 13.3 Reference Generator Comparison

The framework evaluates two reference generators to establish lower and upper comparison points for selected evaluation measures.

| Evaluation Measure | Independent Marginals (Floor) | Member Copies (Ceiling) |
|---|---:|---:|
| Privacy Risk | LOW (-0.013 attack advantage) | HIGH (0.821 attack advantage) |
| Column Pair Trends | 0.830 | 0.990 |
| Predictive Accuracy | 0.512 (equal to guessing) | 0.827 |

In the end-to-end experiment, an honest generator achieved:

- Column Pair Trends: 0.926.
- Privacy Risk: LOW.

Its Column Pair Trends score was between the independent-marginals and member-copy reference values.

### 13.4 Why the Evaluation Protocol Matters

A generator that simply memorised its training data achieved:

- 0.892 predictive accuracy under random splits.
- 0.833 predictive accuracy when evaluated on held-out records.

This supports the use of held-out evaluation whenever a holdout is available.

### 13.5 Validation Issues Identified and Corrected

Testing the framework against data with known properties exposed implementation flaws that could have produced misleading results.

The issues and corrections are documented in:

[`docs/VALIDATION.md`](docs/VALIDATION.md)

| Issue Identified | Effect Before Correction | Result After Correction |
|---|---|---|
| Attack accuracy was measured using 80% members and 20% non-members. Always predicting member could therefore achieve 0.80 accuracy. | Attack advantage of 0.608, incorrectly labelled HIGH risk for leak-free data. | Approximately 0.01, classified as LOW. |
| Members and non-members were scaled using different statistics. | ROC-AUC of 0.659 even with balanced classes. | ROC-AUC of 0.507. |
| Raw Wasserstein distances were averaged across columns with different scales, and chi-square p-values were used as scores. | A perfect generator received a fidelity score of 40.9%. | Fidelity score of 99.3%. |

### 13.6 Experiments on Adult and FIFA Datasets

The framework was applied to the Adult and FIFA datasets.

The reported experimental values are taken from the application's exported reports so that the experiments can be reproduced using the documented workflow.

The following section explains how to reproduce the experiments and locate the corresponding evaluation results.

---

## 14. Reproducing the Adult and FIFA Experiments

The experiments can be reproduced through the Streamlit application.

### Experimental Procedure

1. Launch the application using `streamlit run app.py`.
2. Upload the dataset CSV.
3. For the Adult dataset, add `?` as an additional missing-value marker on the Preprocessing page.
4. Confirm the categorical columns.
5. Select the missing-value treatment and apply preprocessing.
6. Train CTGAN with the holdout enabled. The default holdout is 20%.
7. Record the epochs, batch size, and embedding size. The random seed is saved.
8. Generate synthetic data with the same number of rows as the original dataset.
9. Navigate to the Utility page and select the prediction target.
10. Execute the utility evaluation.
11. Navigate to the Privacy page and execute the membership inference attack.
12. Keep the reference generators enabled.
13. Review the Dashboard.
14. Download the Complete Evaluation Report from the Report page.

### Where to Find the Experimental Results

| Reported Result | Application Location |
|---|---|
| Attack advantage and 95% confidence interval | Privacy page → Membership Inference Attack |
| ROC-AUC, true positive rate, and false positive rate | Privacy page → Membership Inference Attack |
| Median DCR and NNDR for members and non-members | Privacy page → Record-Level Evidence |
| Exact match rates | Privacy page → Record-Level Evidence |
| Comparison against reference generators | Privacy page and Utility page → Reference Generators |
| Data quality and Column Shapes | Utility page |
| Column Pair Trends | Utility page |
| Statistical fidelity | Utility page |
| Predictive utility | Utility page |
| Release decision and framework score | Dashboard |
| Complete experimental results, methodology, settings, and software versions | Downloaded evaluation report |

### Comparing Training Configurations

To compare different training configurations, such as different epoch counts:

1. Repeat the training process using the desired configuration.
2. Generate a new synthetic dataset.
3. Execute the utility evaluation.
4. Execute the privacy evaluation.
5. Download the evaluation report.
6. Compare the resulting reports.

---

## 15. Testing

The framework includes automated tests that validate its metrics against manually calculated answers.

The tests cover:

- Leak-free synthetic data.
- Synthetic data with membership leakage.
- Exact-copy synthetic data.
- Privacy metrics.
- Data quality metrics.
- Statistical fidelity.
- Predictive utility.
- Reference generators.
- Configuration names.
- Evaluation engine behaviour.

### 15.1 Running the Unit Tests

Execute the following commands from the repository root.

**Privacy Core Tests**

```bash
PYTHONPATH=. python tests/test_privacy_core.py
```

**Quality Metrics Tests**

```bash
PYTHONPATH=. python tests/test_quality_metrics.py
```

**Statistical and Utility Tests**

```bash
PYTHONPATH=. python tests/test_stats_and_utility.py
```

**Evaluation Engine and Baseline Tests**

```bash
PYTHONPATH=. python tests/test_engine_and_baselines.py
```

**Configuration Tests**

```bash
PYTHONPATH=. python tests/test_config_names.py
```

### 15.2 End-to-End Testing

An end-to-end test runs the real application page scripts in sequence.

Run it from an empty scratch folder because it writes `data/`, `models/`, and `results/`.

```bash
python path/to/repo/tests/e2e/run_all.py
```

### 15.3 Testing Limitations

Automated tests use stand-ins for CTGAN, XGBoost, SDMetrics, and Streamlit.

Consequently, real CTGAN training and actual Streamlit page rendering still require manual testing.

Installing SDMetrics enables an additional in-app cross-check between the framework's internally implemented quality scores and the library's scores.

---

## 16. Project Structure

The repository is organised into application pages, utility modules, testing modules, and research documentation.

```text
ctgan-privacy-risk-framework/
│
├── app.py
│
├── pages/
│   └── Streamlit application pages
│
├── utils/
│   ├── config.py
│   ├── privacy_metrics.py
│   ├── quality_metrics.py
│   ├── stat_metrics.py
│   ├── ml_utility.py
│   ├── utility_engine.py
│   ├── baselines.py
│   ├── models.py
│   ├── ctgan_info.py
│   ├── provenance.py
│   ├── dataset_utils.py
│   ├── state.py
│   └── storage.py
│
├── tests/
│   ├── test_privacy_core.py
│   ├── test_quality_metrics.py
│   ├── test_stats_and_utility.py
│   ├── test_engine_and_baselines.py
│   ├── test_config_names.py
│   └── e2e/
│       └── run_all.py
│
├── docs/
│   ├── METHODOLOGY.md
│   └── VALIDATION.md
│
├── data/
├── models/
├── results/
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Core Module Descriptions

| Module | Responsibility |
|---|---|
| `app.py` | Application landing page, evaluation overview, and limitations. |
| `pages/` | Streamlit pages for the application workflow. |
| `config.py` | Central configuration for thresholds, weights, seeds, and evaluation rules. |
| `privacy_metrics.py` | Gower distance, DCR, NNDR, and membership inference attack. |
| `quality_metrics.py` | Column Shapes, Column Pair Trends, and validity checks. |
| `stat_metrics.py` | KS statistic, normalised Wasserstein distance, and total variation distance. |
| `ml_utility.py` | Train-on-real versus train-on-synthetic evaluation and model agreement. |
| `utility_engine.py` | Shared evaluation pipeline for synthetic datasets. |
| `baselines.py` | Independent-marginals and member-copy reference generators. |
| `models.py` | Predictive model definitions. |
| `ctgan_info.py` | CTGAN settings and training loss disclosure. |
| `provenance.py` | Software versions recorded in evaluation reports. |
| `dataset_utils.py` | Missing-value handling and safe member/non-member splitting. |
| `state.py` | Application session restoration. |
| `storage.py` | Saved-result management. |
| `tests/` | Unit tests and end-to-end testing. |
| `docs/METHODOLOGY.md` | Evaluation methodology, formulas, and implementation rules. |
| `docs/VALIDATION.md` | Framework validation approach, findings, and corrections. |

---

## 17. Limitations

The framework has several limitations that should be considered when interpreting its results.

### 17.1 One Attack Family

The framework evaluates distance-based membership inference only.

A LOW privacy-risk result does not prove protection against stronger or different attacks, including attribute inference.

### 17.2 Study-Specific Thresholds

The privacy-risk thresholds, composite utility weights, and release decision gates are conventions adopted for this study.

They are explicit and configurable but should not be interpreted as universal privacy standards.

### 17.3 Overlapping Evaluation Measures

Data quality and statistical fidelity partly measure the same underlying properties, particularly column distributions.

The composite utility score is therefore a summary measure rather than three entirely independent pieces of evidence.

### 17.4 External Synthetic Generators

When an externally generated synthetic dataset is uploaded, the original training set may be unknown.

The privacy evaluation uses a labelled reference split. Consequently, the result is comparative rather than a definitive measurement of the external generator's actual training-data leakage.

### 17.5 Held-Out Utility Evaluation

When a holdout is available, predictive models are evaluated on records that the generator never saw.

Without a holdout, random splits can make a memorising generator appear stronger. The application discloses this limitation.

### 17.6 Record Cap

To bound runtime, the membership inference attack uses at most:

- 5,000 members.
- 5,000 non-members.

Records are selected using seeded random sampling, and the actual number used is printed.

### 17.7 CTGAN Interpretability

CTGAN's learned weights are not directly interpretable.

The framework therefore evaluates the model through its generated outputs and comparisons against reference generators.

Training settings, loss curves, and library versions are recorded.

Training loss indicates training behaviour, not data quality or privacy.

### 17.8 Tree-Model Feature Importance

Random Forest and XGBoost feature-importance measures can favour features with many distinct values.

Model agreement is informational and does not contribute to a composite score.

---

## 18. Research Contributions

This project contributes an empirical approach to evaluating the privacy–utility trade-off in synthetic tabular data.

Its principal contributions include:

1. **Integrated Privacy and Utility Evaluation:** A unified framework for examining statistical fidelity, data quality, predictive utility, and privacy risk.
2. **Distance-Based Membership Inference:** An interpretable attack mechanism for evaluating potential training-data membership leakage.
3. **Reference Generator Benchmarking:** Lower and upper reference points for interpreting selected privacy and utility results.
4. **Empirical Framework Validation:** Testing against simulated datasets with known leakage characteristics to identify and correct misleading evaluation outcomes.
5. **Reproducible Experimental Workflow:** Centralised configuration, saved experimental settings, software provenance, and downloadable reports.
6. **Privacy-Aware Release Decision:** A decision mechanism that evaluates utility and privacy independently, preventing strong utility results from concealing poor privacy outcomes.

The framework is intended to support research, experimentation, and further development in synthetic data evaluation and privacy-preserving AI.

---

## 19. References and Further Reading

The following publications and resources provide the theoretical and technical foundations for the framework.

### Synthetic Data Generation

**1. Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019).**

*Modeling Tabular Data using Conditional GAN.*

Advances in Neural Information Processing Systems (NeurIPS 2019).

- [Official NeurIPS Paper](https://proceedings.neurips.cc/paper_files/paper/2019/hash/254ed7d2de3b23ab10936522dd547b78-Abstract.html)
- [CTGAN GitHub Repository](https://github.com/sdv-dev/CTGAN)

**2. Patki, N., Wedge, R., & Veeramachaneni, K. (2016).**

*The Synthetic Data Vault.*

IEEE International Conference on Data Science and Advanced Analytics (DSAA).

- [DOI: 10.1109/DSAA.2016.49](https://doi.org/10.1109/DSAA.2016.49)
- [SDV GitHub Repository](https://github.com/sdv-dev/SDV)

### Membership Inference and Privacy Attacks

**3. Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017).**

*Membership Inference Attacks Against Machine Learning Models.*

IEEE Symposium on Security and Privacy.

- [DOI: 10.1109/SP.2017.41](https://doi.org/10.1109/SP.2017.41)
- [Research Paper](https://arxiv.org/abs/1610.05820)

**4. Yeom, S., Giacomelli, I., Fredrikson, M., & Jha, S. (2018).**

*Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.*

IEEE Computer Security Foundations Symposium.

- [DOI: 10.1109/CSF.2018.00027](https://doi.org/10.1109/CSF.2018.00027)

**5. Hayes, J., Melis, L., Danezis, G., & De Cristofaro, E. (2019).**

*LOGAN: Membership Inference Attacks Against Generative Models.*

Proceedings on Privacy Enhancing Technologies (PoPETs).

- [Official Publication](https://petsymposium.org/popets/2019/popets-2019-0008.php)
- [DOI: 10.2478/popets-2019-0008](https://doi.org/10.2478/popets-2019-0008)

**6. Stadler, T., Oprisanu, B., & Troncoso, C. (2022).**

*Synthetic Data: Anonymisation Groundhog Day.*

31st USENIX Security Symposium.

- [Official USENIX Publication](https://www.usenix.org/conference/usenixsecurity22/presentation/stadler)

### Distance and Similarity Measurement

**7. Gower, J. C. (1971).**

*A General Coefficient of Similarity and Some of Its Properties.*

Biometrics, 27(4), 857–871.

- [DOI: 10.2307/2528823](https://doi.org/10.2307/2528823)

### Datasets

**8. Becker, B., & Kohavi, R. (1996).**

*Adult / Census Income Dataset.*

UCI Machine Learning Repository.

- [Official Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult)

**9. FIFA Dataset**

The FIFA player-performance dataset was also used in the project's experimental evaluation. Refer to the dataset source and version recorded in the corresponding experimental materials when reproducing the FIFA experiment.

### Technical Documentation

- [CTGAN Documentation and Source Code](https://github.com/sdv-dev/CTGAN)
- [SDMetrics Official Documentation](https://docs.sdv.dev/sdmetrics)
- [SDMetrics Quality Metrics](https://docs.sdv.dev/sdmetrics/data-metrics/quality)
- [PyTorch Documentation](https://docs.pytorch.org/docs/stable/index.html)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 20. Author

**Kayode Olabode**

Data Governance and Quality Analyst | Data Privacy | AI Governance | Synthetic Data Research

**Academic Background**

- Master of Information Technology (MIT) — Miva Open University.
- Master of Information Management (MIM) — Ahmadu Bello University.
- Bachelor of Engineering (B.Eng.) in Agricultural and Environmental Engineering — Federal University of Technology, Akure.

**Research Interests**

- Privacy-Preserving Artificial Intelligence.
- Synthetic Data Generation and Evaluation.
- Data Privacy and Protection.
- Trustworthy and Responsible AI.
- Data Governance and Quality.
- Membership Inference Attacks.
- Privacy–Utility Trade-offs.

**Contact**

- Email: [olabodekayodem@gmail.com](mailto:olabodekayodem@gmail.com)
- GitHub: [OlabodeKayodem](https://github.com/OlabodeKayodem)
- Research Repository: [CTGAN Privacy Risk Framework](https://github.com/OlabodeKayodem/ctgan-privacy-risk-framework)

---

## 21. Citation

If you use this framework in your research, academic work, or software development, please cite the dissertation and the associated software repository.

### BibTeX Citation

```bibtex
@mastersthesis{olabode2026synthetic,
  author  = {Olabode, Kayode},
  title   = {Quantifying Privacy Risk in Synthetic Tabular Data},
  school  = {Miva Open University},
  year    = {2026},
  type    = {Master of Information Technology Dissertation},
  note    = {Software available at: https://github.com/OlabodeKayodem/ctgan-privacy-risk-framework}
}
```

### Repository

[https://github.com/OlabodeKayodem/ctgan-privacy-risk-framework](https://github.com/OlabodeKayodem/ctgan-privacy-risk-framework)

---

## 22. License

This project is released under the MIT License.

The framework is intended for academic research, experimentation, and further development in synthetic data generation, privacy evaluation, and trustworthy AI.

