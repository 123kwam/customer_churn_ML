# Project Plan — Customer Churn Prediction
### Introduction to Machine Learning Assignment

> **Team:** Kwame Sakyi · Paa Kwadwo · Abdul
> **Purpose of this document:** a complete, rubric-driven plan for the code (`.py` script) and the ≤6-page **Word** report, grounded in the actual dataset.

### Team's locked-in decisions
- **One model only** (teacher's rule): we **build Random Forest**. We still *discuss* other models in writing and explain why Random Forest is the most suitable — discussing alternatives is allowed and helps the grade.
- **Drop the 300 duplicate rows.**
- **Report = Word document (.docx)**, written in **simple, high-school-level language** — short sentences, easy words, plain grammar.
- **Code = intermediate level**, realistic — clear and correct, but not "expert/pro". Comments a normal student would write.
- **Every decision we make must be explained in the report.**

---

## 0. Dataset at a glance (from exploration)

| Property | Finding | What we do about it |
|---|---|---|
| Source | Iranian Telecom churn dataset (UCI ML Repository) | Cite in references |
| Size | 3,150 rows × 14 columns | Small — fast to run |
| Missing values | **None** | Say so in report; no filling needed |
| Duplicate rows | **300** | **Drop them** (decided) → ~2,850 rows left |
| Target | `Churn` (0/1) | Binary classification |
| Class balance | **15.7% churn (5.36 : 1)** | **Imbalanced** → accuracy is misleading; use F1/recall/ROC-AUC; use `class_weight='balanced'` |
| Redundancy | `Age` & `Age Group` perfectly collinear | Drop `Age Group`, keep `Age` (explain why) |
| Scale spread | `Seconds of Use` up to 17,090 vs binary flags | **No scaling needed** — Random Forest doesn't care about scale (explain why) |

### Feature inventory

| Feature | Type | Notes |
|---|---|---|
| Call Failure | Numeric (count) | 0–36 |
| Complains | **Binary** {0,1} | **Strongest predictor** (corr +0.53); complainers churn 83% |
| Subscription Length | Numeric | 3–47 months; near-zero corr |
| Charge Amount | Ordinal | 0–10 |
| Seconds of Use | Numeric | 0–17090 |
| Frequency of use | Numeric | 0–255 |
| Frequency of SMS | Numeric | 0–522 |
| Distinct Called Numbers | Numeric | 0–97 |
| Age Group | Ordinal | 1–5 (collinear with Age → drop) |
| Tariff Plan | **Binary** {1,2} | |
| Status | **Binary** {1,2} | 2nd strongest predictor (corr +0.50) |
| Age | Ordinal | {15,25,30,45,55} |
| Customer Value | Numeric (float) | 0–2165 |
| **Churn** | **Target** {0,1} | 15.7% positive |

### Correlation with churn (strongest → weakest)
`Complains +0.53` · `Status +0.50` · `Frequency of use −0.30` · `Seconds of Use −0.30` · `Customer Value −0.29` · `Distinct Called Numbers −0.28` · `Frequency of SMS −0.22` · `Charge Amount −0.20` · weak: `Tariff Plan`, `Subscription Length`, `Age`, `Age Group`, `Call Failure`.

---

## 1. How the plan maps to the grading rubric

The recurring theme for top marks: **explain every decision · discuss alternatives in writing · interpret results in the churn business context.**

| # | Criterion | "Excellent" trigger | Our action |
|---|---|---|---|
| 1 | Report quality | Professional structure/language; APA refs; good figures/tables | ≤6 pages, simple clear language, APA refs, every claim has a figure/table |
| 2 | Implementation | Correct code matching report; suitable libs; documented | Clean intermediate `.py` with comments; pandas/sklearn/matplotlib/seaborn; report matches code |
| 3 | Data exploration | Extensive + creative methods → surprising results | Univariate + bivariate + correlation heatmap + churn-rate-by-feature |
| 4 | Preprocessing | Steps motivated (+ literature), alternatives considered, detailed | Explain drop-duplicates, drop Age Group, no scaling, imbalance handling — each with reason |
| 5 | Prediction model | Alternatives **discussed**; choice motivated by literature + data properties | Build Random Forest; discuss LogReg/Tree/Boosting in writing; motivate RF with data + literature |
| 6 | Evaluation | Extensive experiment; interpreted vs literature + original problem | Stratified split + CV, multiple metrics, ROC/PR curves, confusion matrix, business meaning |

**Pass guardrail:** at most one criterion ≤ "insufficient" and at most one "poor". Target = **20–23 points → grade 9.0–10.0**.

> **Note on the one-model rule:** Rubric 5's "excellent" wants alternatives *discussed*. We can't *train* more than one model, but we CAN write a paragraph comparing Logistic Regression, Decision Tree, and Gradient Boosting and explain why we picked Random Forest. That satisfies "alternatives discussed" without breaking the teacher's rule.

---

## 2. Code architecture (`churn_prediction.py`)

Single `.py` script (NOT a notebook — required), intermediate level, organized into simple documented functions:

```
churn_prediction.py
├── top comment block (title, team names, dataset, goal)
├── imports                      # pandas, numpy, matplotlib, seaborn, sklearn
├── load_data(path)              # Step 1
├── explore_data(df)             # Step 2 — print stats, save figures
├── clean_data(df)               # Steps 3-4 — drop duplicates, drop Age Group
├── make_X_y(df)                 # split features/target
├── train_and_evaluate(X, y)     # Steps 5-8 — split, train RF, metrics, curves
├── small plot helpers           # save figures to /figures
└── main()  + if __name__ == ... # run everything in order
```

**Code style:** normal comments explaining *why*, fixed `random_state=42` so results repeat, figures saved into a `figures/` folder, no clever one-liners — readable like a good student wrote it.

---

## 3. Step 1 — Load the data
- `pd.read_csv("13 Customer Churn.csv")`.
- Print shape, column names, `.head()`, `.info()`, check missing values.
- **Report:** one short paragraph + small head() table.

---

## 4. Step 2 — Data exploration (rubric 3)

Goal: **extensive + a couple of "surprising" findings.**

**Univariate**
- `.describe()` for numbers; value counts for the binary/ordinal columns.
- Histograms for `Seconds of Use`, `Frequency of use`, `Customer Value` → right-skewed.

**Target**
- Bar chart of Churn vs No-Churn → show the **15.7% imbalance**.

**Bivariate (the strong, surprising findings)**
- **Churn rate by `Complains`** → 10% vs **83%** (lead figure).
- **Churn rate by `Status`** → 5% vs 47%.
- Box plots of usage features split by churn (churners use the service less).

**Multivariate**
- **Correlation heatmap** of all features.
- Note `Age` ↔ `Age Group` are basically the same column.

**Surprising results to highlight:** complaints matter most; how long someone has been a customer and their age barely matter. Churn is mostly about being unhappy / inactive, not demographics.

---

## 5. Steps 3–4 — Preprocessing (rubric 4) — each step explained in report

| Step | Decision | Reason (for the report) | Alternatives (discuss in writing) |
|---|---|---|---|
| **Duplicates** | **Drop 300 duplicate rows** | Same rows repeated can bias the model and leak between train/test; cleaner data | Keep them (rejected) |
| **Redundant column** | Drop `Age Group`, keep `Age` | They carry the exact same info; keeping both is pointless | Keep both (rejected) |
| **Scaling** | **No scaling** | Random Forest splits on thresholds, so the size of numbers doesn't matter | StandardScaler (only needed for LogReg/SVM) |
| **Encoding** | None needed | All columns are already numbers; binary flags already 0/1 or 1/2 | One-hot (not needed here) |
| **Class imbalance** | `class_weight='balanced'` in Random Forest | Makes the model pay more attention to the rare churners; cite He & Garcia (2009) | SMOTE oversampling, undersampling (mention as options) |
| **Leakage guard** | Split into train/test **before** training; fit only on train | Standard good practice so the test is fair | — |

**Report:** show row count before/after dropping duplicates + the decisions table above with reasons.

---

## 6. Step 5–7 — Model: Random Forest only (rubric 5)

**The one model we build: Random Forest.** Motivation to write in the report (simple words + a little literature):
- Works well on tables of numbers like ours (Breiman, 2001; Grinsztajn et al., 2022 — tree ensembles are strong on tabular data).
- We can tell it to care more about the rare churners (`class_weight='balanced'`).
- It does **not** need the numbers scaled first.
- It finds patterns that are not straight lines (e.g. complaints + low usage together).
- It gives **feature importance**, so we can show which things drive churn → matches our exploration.
- It usually beats a single decision tree and overfits less.

**Alternatives we discuss (but do NOT build, per teacher's one-model rule):**
- **Logistic Regression** — simple and easy to read, but assumes straight-line relationships and needs scaling; weaker on complex patterns.
- **Single Decision Tree** — easy to understand but overfits and is less accurate.
- **Gradient Boosting (XGBoost)** — can be a bit more accurate but is harder to tune and more advanced than we need.

**Split (Step 6):** stratified train/test (75/25, `stratify=y`, `random_state=42`) so both sets keep the 15.7% churn rate.

**Training (Step 7):** fit the Random Forest on the training set. Optional: light check of a couple of settings (e.g. number of trees) — keep it simple.

---

## 7. Step 8 — Evaluation experiment (rubric 6)

**Experiment:** train the Random Forest, check it with **stratified 5-fold cross-validation** on the training data, then report final scores on the held-out test set. That is our experiment.

**Metrics (imbalance-aware — important):**
- **Main:** F1-score, Recall (we want to catch churners), ROC-AUC.
- **Also:** Precision, Accuracy (and explain why accuracy alone is misleading here).
- **Confusion matrix.**
- **ROC curve + Precision-Recall curve.**
- **Feature importance bar chart** → ties back to the complaints finding.

**Interpretation (needed for top marks):**
- Plain-English business meaning: "the model catches X% of customers who will leave, so the company can try to keep them."
- Link back to exploration: complaints and status are the biggest signals → the company should act on complaints fast.
- Talk about the precision/recall trade-off for retention.
- Compare our scores to other churn studies (literature).

---

## 8. Report structure (≤6 pages, Word .docx, simple language)

| § | Section | Content | Rubric |
|---|---|---|---|
| — | Title + team names | Kwame Sakyi, Paa Kwadwo, Abdul | 1 |
| 1 | **Introduction** | What churn is, why it costs telecom money, our goal | 1 |
| 2 | **The dataset & exploration** | Source, features table, key charts, surprising findings | 3 |
| 3 | **Preprocessing** | Drop duplicates, drop Age Group, no scaling, imbalance — with reasons | 4 |
| 4 | **The model** | Why Random Forest; other models discussed | 5 |
| 5 | **How we built it** | Train/test split, settings, training | 2,5 |
| 6 | **How we tested it** | Experiment set-up, CV, which metrics and why | 6 |
| 7 | **Results** | Scores table, curves, confusion matrix, feature importance | 6 |
| 8 | **Conclusion & discussion** | What we found, limits, advice for the company, future work | 1,6 |
| 9 | **References** | APA style; dataset + a few ML papers | 1 |

**Page budget:** Intro 0.5 · Data+EDA 1.5 · Preprocessing 1 · Model 0.75 · Build+Test 0.75 · Results 1 · Conclusion 0.5. Figures count toward pages — keep them tight.

---

## 9. Literature to cite (APA) — shortlist
- **Dataset:** UCI Machine Learning Repository — Iranian Churn Dataset.
- **Random Forest:** Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
- **Tabular ML:** Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on tabular data? *NeurIPS.*
- **Imbalance:** He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE TKDE, 21*(9), 1263–1284. (and Chawla et al., 2002 — SMOTE, mentioned as an option)
- **Telecom churn:** a churn-prediction application/survey paper.
- **Metrics under imbalance:** Saito, T., & Rehmsmeier, M. (2015). The PR plot is more informative than the ROC plot on imbalanced datasets. *PLOS ONE.*

---

## 10. Libraries
`pandas`, `numpy` · `matplotlib`, `seaborn` · `scikit-learn` (split, RandomForest, metrics, cross-validation). No need for xgboost or imbalanced-learn since we use one model with `class_weight`.

---

## 11. Execution order
1. ✅ Explore data → done
2. ✅ Update this plan for team decisions → done
3. ☐ Write `churn_prediction.py` (load, explore, clean, train RF, evaluate, save figures)
4. ☐ Run it end-to-end; collect real numbers + figures
5. ☐ Write the Word report (.docx) in simple language using the real results
6. ☐ Check report ≤6 pages, finalize APA references, proofread

---

## 12. Decisions — all confirmed ✅
1. Duplicates → **drop**. ✅
2. Imbalance → **`class_weight='balanced'`** (discuss SMOTE as an option). ✅
3. Model → **Random Forest only** (discuss alternatives in writing). ✅
4. Team → **Kwame Sakyi, Paa Kwadwo, Abdul**. ✅
5. Report format → **Word .docx, simple language**. ✅
6. Code level → **intermediate, realistic**. ✅
