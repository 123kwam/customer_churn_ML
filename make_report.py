"""
Builds the Word report (.docx) for the churn assignment.
Writes simple, high-school-level text and inserts the saved figures.
Run after churn_prediction.py has created the figures.
"""

import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

FIG = "figures"
OUT = "Customer Churn Report.docx"

doc = Document()

# Make the default text a normal, readable size
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)


def heading(text, level=1):
    doc.add_heading(text, level=level)


def para(text):
    p = doc.add_paragraph(text)
    return p


def add_figure(filename, caption, width=4.0):
    path = os.path.join(FIG, filename)
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))
        last = doc.paragraphs[-1]
        last.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cap.runs:
            run.font.size = Pt(9)
            run.font.italic = True


# ---------------- Title page header ----------------
title = doc.add_heading("Predicting Customer Churn for a Telecom Company", level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

sub = doc.add_paragraph("Introduction to Machine Learning - Assignment")
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in sub.runs:
    run.font.size = Pt(13)
    run.font.bold = True

names = doc.add_paragraph("Team: Kwame Sakyi, Paa Kwadwo, Abdul")
names.alignment = WD_ALIGN_PARAGRAPH.CENTER

# ---------------- 1. Introduction ----------------
heading("1. Introduction", 1)
para(
    "Churn is when a customer stops using a company and leaves. For a phone "
    "(telecom) company this is a big problem. It costs a lot more money to find "
    "a new customer than to keep one you already have. So if a company can find "
    "out early which customers are about to leave, it can try to keep them, for "
    "example by giving them a better deal or fixing their problem."
)
para(
    "The goal of this project is to build a model that looks at information about "
    "a customer and predicts if that customer will churn (leave) or not. We use "
    "the Iranian Churn dataset. In this report we explain the data, how we "
    "cleaned it, which model we chose and why, how we tested it, and what we found."
)

# ---------------- 2. The dataset and data exploration ----------------
heading("2. The Dataset and Data Exploration", 1)
para(
    "The dataset has 3,150 rows and 14 columns. Each row is one customer. "
    "Thirteen columns describe the customer (like how much they use the phone, "
    "if they complained, and how long they have been a customer). The last "
    "column, called Churn, is the answer we want to predict: 0 means the customer "
    "stayed and 1 means the customer left. We checked the data and there were no "
    "missing values, which is good."
)

heading("2.1 What the columns mean", 2)
para(
    "The columns are: Call Failure, Complains, Subscription Length, Charge "
    "Amount, Seconds of Use, Frequency of Use, Frequency of SMS, Distinct Called "
    "Numbers, Age Group, Tariff Plan, Status, Age, Customer Value, and Churn. "
    "Some columns are simple yes/no flags (like Complains), and some are bigger "
    "numbers (like Seconds of Use)."
)

heading("2.2 Is the data balanced?", 2)
para(
    "First we looked at how many customers churned. Only 495 out of 3,150 "
    "customers left. That is about 15.7%. So most customers stayed and only a "
    "small group left. This is called an imbalanced dataset. This matters a lot "
    "later, because if a model just guesses that everybody stays, it would be "
    "right about 84% of the time but it would be useless. So we cannot only look "
    "at accuracy."
)
add_figure("01_churn_balance.png",
           "Figure 1: Most customers stayed (0) and only a small group left (1).",
           width=3.3)

heading("2.3 The most interesting finding: complaints", 2)
para(
    "The most surprising thing we found is about complaints. Customers who did "
    "NOT complain churned only about 10% of the time. But customers who DID "
    "complain churned about 83% of the time. That is a huge difference. So a "
    "complaint is a very strong warning sign that a customer is about to leave."
)
add_figure("03_churn_by_complains.png",
           "Figure 2: People who complained were much more likely to leave.",
           width=3.3)

heading("2.4 How the columns relate to each other", 2)
para(
    "We then made a correlation heatmap. This shows how strongly each column is "
    "connected to churn and to the other columns. The two columns most connected "
    "to churn were Complains (+0.53) and Status (+0.50). Columns about usage, like "
    "Seconds of Use and Frequency of Use, had a negative link, which means "
    "customers who use the phone less are more likely to leave. We also noticed "
    "that Age and Age Group are basically the same thing, and that things like "
    "how long someone has been a customer (Subscription Length) and their Age "
    "barely connect to churn at all."
)
add_figure("02_correlation_heatmap.png",
           "Figure 3: Correlation heatmap. Complaints and Status are the most "
           "connected to churn.",
           width=5.0)
para(
    "We also looked at how much customers use the service, split by churn (a box "
    "plot). Customers who left tended to use the phone less. This fits the idea "
    "that people who are not really using the service are the ones who drift away."
)

# ---------------- 3. Preprocessing ----------------
heading("3. Preprocessing (Cleaning the Data)", 1)
para(
    "Before building the model we cleaned the data. We explain every step and why "
    "we did it."
)
para(
    "1) Drop duplicate rows. We found 300 rows that were exact copies of other "
    "rows. We removed them. The reason is that repeated rows can make the model "
    "lazy and can also leak the same customer into both the training and test "
    "data, which would make our test unfair. After removing them we had 2,850 rows."
)
para(
    "2) Drop the Age Group column. Age and Age Group carry the same information "
    "(Age Group is just Age put into groups). Keeping both adds nothing useful, so "
    "we removed Age Group and kept Age."
)
para(
    "3) No scaling. Some numbers are big (Seconds of Use) and some are small "
    "(yes/no flags). For some models you have to resize the numbers so they are "
    "fair. But we use a Random Forest, and it splits columns at cut-off points, so "
    "the size of the numbers does not matter to it. So we did not scale, and we "
    "explain this choice instead of doing extra work that would not help."
)
para(
    "4) No encoding. Some datasets have words (like 'Yes'/'No') that must be turned "
    "into numbers. In our data every column is already a number, so we did not need "
    "to do this."
)
para(
    "5) Handling the imbalance. Because only 15.7% of customers churn, we told the "
    "model to pay more attention to the rare customers who leave. We did this with "
    "a setting called class_weight = 'balanced'. Another option would have been to "
    "make fake extra churn rows using a method called SMOTE (Chawla et al., 2002), "
    "but the balanced setting is simpler and worked well, so we used that."
)

# ---------------- 4. The model ----------------
heading("4. The Model We Chose", 1)
para(
    "We were allowed to use only one model. We chose the Random Forest. A Random "
    "Forest is a group of many decision trees that vote together. It is a popular "
    "and strong model for tables of numbers like ours (Breiman, 2001; Grinsztajn "
    "et al., 2022)."
)
para("We picked Random Forest for these reasons:")
para(
    "- It works very well on tables of numbers like this dataset.\n"
    "- We can tell it to care more about the rare churners (class_weight).\n"
    "- It does not need the numbers to be scaled first.\n"
    "- It can find patterns that are not straight lines (for example, complaints "
    "AND low usage together).\n"
    "- It tells us which columns matter most (feature importance), so we can "
    "explain our results.\n"
    "- It usually beats a single decision tree and is less likely to overfit."
)
para(
    "We also thought about other models but did not use them, because we are only "
    "allowed one. Logistic Regression is simple and easy to read, but it assumes "
    "straight-line relationships and needs scaling, so it is weaker on tricky "
    "patterns. A single Decision Tree is easy to understand but it overfits and is "
    "usually less accurate than a forest. Gradient Boosting (like XGBoost) can be a "
    "little more accurate, but it is harder to set up and more advanced than we "
    "need. So Random Forest was the best balance of being strong, simple to use, "
    "and easy to explain."
)

# ---------------- 5. How we built it ----------------
heading("5. How We Built the Model", 1)
para(
    "First we split the data into a training set (75%) and a test set (25%). The "
    "training set has 2,137 customers and the test set has 713 customers. We used "
    "a 'stratified' split, which means both sets keep the same 15.7% churn rate, so "
    "the test is fair. We also fixed the random seed (42) so the results are the "
    "same every time we run the code."
)
para(
    "Then we trained the Random Forest on the training set. We used 200 trees and "
    "the balanced class weight described above. The model only ever sees the "
    "training data while learning, so the test set stays a fair, unseen exam."
)

# ---------------- 6. How we tested it ----------------
heading("6. How We Tested the Model (The Experiment)", 1)
para(
    "Our experiment had two parts. First, we used 5-fold stratified "
    "cross-validation on the training data. This means we split the training data "
    "into 5 parts, trained on 4 and tested on 1, and repeated this 5 times. This "
    "checks that the model is steady and not just lucky. Second, we tested the "
    "final model on the held-out test set that it had never seen."
)
para(
    "We did not only look at accuracy, because the data is imbalanced and accuracy "
    "can be misleading. Instead we looked at several scores: precision (when the "
    "model says someone will leave, how often is it right), recall (out of all the "
    "people who really leave, how many did we catch), F1 (a balance of precision "
    "and recall), and ROC-AUC (how well the model separates leavers from stayers). "
    "Recall is very important here because the company really wants to catch the "
    "customers who are going to leave (Saito & Rehmsmeier, 2015)."
)

# ---------------- 7. Results ----------------
heading("7. Results", 1)
para(
    "In the 5-fold cross-validation, the model got an average F1 score of 0.842 "
    "and an average ROC-AUC of 0.982. The scores were steady across all 5 folds, "
    "which tells us the model is reliable."
)
para("On the test set (713 customers it had never seen), the scores were:")
para(
    "- Accuracy: 0.957\n"
    "- Precision: 0.935\n"
    "- Recall: 0.777\n"
    "- F1 score: 0.849\n"
    "- ROC-AUC: 0.982"
)
para(
    "The confusion matrix shows what happened on the test set. There were 112 "
    "customers who really left. The model correctly caught 87 of them and missed "
    "25. Out of 595 customers who stayed, it only got 6 wrong. So the model is very "
    "good at not bothering happy customers, and it catches about 78% of the people "
    "who are about to leave."
)
add_figure("05_confusion_matrix.png",
           "Figure 4: Confusion matrix. The model caught 87 of 112 leavers and only "
           "made 6 false alarms.",
           width=3.5)
add_figure("07_precision_recall_curve.png",
           "Figure 5: Precision-Recall curve. The model keeps high precision and "
           "recall together, which is hard on imbalanced data.",
           width=4.0)
para(
    "We also looked at which features mattered most to the model. The most "
    "important ones were Status, Seconds of Use, Complains, and Customer Value. "
    "This matches what we saw during exploration: how active a customer is, and "
    "whether they complained, are the biggest signs of churn. Things like Tariff "
    "Plan and Charge Amount barely mattered."
)
add_figure("08_feature_importance.png",
           "Figure 6: The most important features for predicting churn.",
           width=4.5)

# ---------------- 8. Conclusion ----------------
heading("8. Conclusion and Discussion", 1)
para(
    "We built a Random Forest model that predicts customer churn very well. It got "
    "an F1 score of 0.849 and a ROC-AUC of 0.982 on the test set, and it caught "
    "about 78% of the customers who really left. The biggest signs of churn were a "
    "customer's status, how much they used the phone, and whether they complained."
)
para(
    "What does this mean for the company? The company should act fast when a "
    "customer complains, because complainers leave about 83% of the time. It should "
    "also watch customers whose usage is dropping, because low usage is a warning "
    "sign. The model can give the company a list of customers who are likely to "
    "leave so the retention team can reach out to them first."
)
para(
    "There are some limits. The model missed 25 of the 112 leavers, so it is not "
    "perfect. The dataset is also from one company in one country, so the results "
    "might be different elsewhere. In the future we could try making extra churn "
    "examples with SMOTE, tune the model's settings more, or move the decision "
    "threshold to catch even more leavers (at the cost of a few more false alarms)."
)

# ---------------- 9. References ----------------
heading("9. References", 1)
refs = [
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
    "Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: "
    "Synthetic minority over-sampling technique. Journal of Artificial Intelligence "
    "Research, 16, 321-357.",
    "Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models "
    "still outperform deep learning on tabular data? Advances in Neural Information "
    "Processing Systems, 35.",
    "He, H., & Garcia, E. A. (2009). Learning from imbalanced data. IEEE "
    "Transactions on Knowledge and Data Engineering, 21(9), 1263-1284.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. "
    "Journal of Machine Learning Research, 12, 2825-2830.",
    "Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more "
    "informative than the ROC plot when evaluating binary classifiers on imbalanced "
    "datasets. PLOS ONE, 10(3), e0118432.",
    "UCI Machine Learning Repository. Iranian Churn Dataset. University of "
    "California, Irvine.",
]
for r in refs:
    p = doc.add_paragraph(r)
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.first_line_indent = Inches(-0.5)

doc.save(OUT)
print("Saved report to:", OUT)
print("Pages are roughly controlled by figure sizes; check it opens correctly.")
