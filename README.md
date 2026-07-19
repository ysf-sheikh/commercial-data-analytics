# Retail Strategy & Category Performance Analytics Engine
## Quantium Data Analytics Simulation

An end-to-end retail commercial intelligence system. This toolkit processes high-volume transactional logs, profiles granular consumer cohorts, and evaluates experimental regional layout optimizations through statistical control matching.

---

## Strategic Overview

Supermarket category managers require data-driven guardrails to confirm whether floor layout changes yield valid commercial growth or capture random seasonal noise. This repository addresses this objective in a two-stage analytics pipeline:
1. **Customer Segmentation & Affinity Engine:** Identifies high-value buyer cohorts and computes affinity indexing across packet dimensions and brand distributions.
2. **Experimental Store Trial Evaluator:** Programmatically matches experimental locations with baseline locations using optimized distance and correlation scoring, checking sales performance via localized hypothesis testing.

---

## Architecture & Implementation Details

### Module 1: Customer Cohort Segmentation (`customer_behavior_analysis.py`)
Processes unstructured raw logs to map strategic consumer metrics across demographic dimensions (`LIFESTAGE` and `PREMIUM_CUSTOMER`).
* **Data Hygiene Filters:** Isolates text-based product anomalies (e.g., separating non-chip lines like dipping salsas) and eliminates structural anomalies like industrial wholesale purchases.
* **Affinity Matrix Indexing:** To pinpoint growth opportunities, product selections are evaluated against a baseline cohort via relative affinity scoring:

$$\text{Affinity Index} = \frac{\% \text{ of Target Cohort Purchases for Feature}}{\% \text{ of Baseline Cohort Purchases for Feature}}$$

An affinity threshold greater than $1.0$ indicates an over-indexing preference, providing a clear mathematical signal for floor displays or tailored package bundles.

#### **Cohort Insights Visualizations:**
<img width="1200" height="600" alt="customer_counts_by_segment" src="https://github.com/user-attachments/assets/69a97ac3-df04-489b-9e23-c7d23e5b0933" />
<img width="1200" height="600" alt="sales_by_segment" src="https://github.com/user-attachments/assets/8fd6bb49-47b9-4f1a-9c85-07acdba4a2e6" />
<img width="1000" height="600" alt="transactions_over_time" src="https://github.com/user-attachments/assets/de16f6dc-137f-4ded-98db-3615f3f554d4" />

---

### Module 2: A/B Trial Layout Evaluation (`segment_performance_evaluation.py`)
Evaluates physical retail store tests implemented in target branches (`77`, `86`, and `88`) relative to un-modified control locations over a multi-month trial window.

* **Control Store Selector:** Instead of relying on manual matching, control locations are selected using a compound score weighting a Pearson Product-Moment Correlation against a Min-Max Normalized Magnitude Distance across historical pre-trial sales ($totSales$) and customer traffic volumes ($nCustomers$).
* **Statistical Uplift Verification:** Applies a variance-scaled tracking model over the trial period. The engine estimates variance within the pre-trial baseline period and flags trial deviations via a modified Welch's $t$-statistic comparison:

$$t = \frac{\text{Percentage Difference}_{\text{Trial}} - \text{Mean}(\text{Percentage Difference}_{\text{Pre-Trial}})}{\text{Standard Deviation}(\text{Percentage Difference}_{\text{Pre-Trial}})}$$

Significant store layouts are categorized by bounding deviations against a $95\%$ statistical confidence threshold.

#### **A/B Performance Visualizations:**
<img width="1650" height="750" alt="trial_assessment_77_nCustomers" src="https://github.com/user-attachments/assets/7747a10b-0dc8-4f8d-86ce-292854f70481" />
<img width="1650" height="750" alt="trial_assessment_77_totSales" src="https://github.com/user-attachments/assets/9a57c028-e721-48a4-84f9-22d1c6f87758" />
<img width="1650" height="750" alt="trial_assessment_86_nCustomers" src="https://github.com/user-attachments/assets/596086c8-8e09-46e2-ab2d-2cf0856bc41b" />
<img width="1650" height="750" alt="trial_assessment_86_totSales" src="https://github.com/user-attachments/assets/9d87a6b8-10d8-4d6b-abd2-894948a4cd40" />
<img width="1650" height="750" alt="trial_assessment_88_nCustomers" src="https://github.com/user-attachments/assets/05a18ea2-725f-41ed-96cd-cfc47623158c" />
<img width="1650" height="750" alt="trial_assessment_88_totSales" src="https://github.com/user-attachments/assets/9d89f821-6740-4683-ad52-ad19e7596c35" />

---

## Installation
Ensure Python 3.9+ is available on your local instance. Install dependencies via pip:
```bash
pip install -r requirements.txt
```

---

## Certification
<img width="1951" height="1373" alt="Quantium Data Analysis" src="https://github.com/user-attachments/assets/69580e5c-92c0-493e-b43c-31307c60a7bd" />
