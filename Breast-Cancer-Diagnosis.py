import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, classification_report
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

#  EXPLORATORY DATA ANALYSIS (EDA)

# Load dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target
df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})


print("EXPLORATORY DATA ANALYSIS")
print(f"\nDataset shape : {df.shape}")
print(f"Features      : {len(data.feature_names)}")
print(f"Classes       : Malignant (0) = {(df.target==0).sum()} | "
      f"Benign (1) = {(df.target==1).sum()}")

# Descriptive statistics
print("\n Descriptive Statistics (first 5 features) ")
print(df[list(data.feature_names[:5])].describe().round(2))

# Missing data check
print("\n Missing Values ")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "No missing values found.")

# Class distribution plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("EDA — Breast Cancer Diagnostic Dataset", fontsize=14, fontweight="bold")

counts = df["diagnosis"].value_counts()
axes[0].bar(counts.index, counts.values, color=["#e74c3c", "#2ecc71"], edgecolor="black")
axes[0].set_title("Class Distribution")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 2, str(v), ha="center", fontweight="bold")

# Feature distributions (mean radius, mean texture, mean area)
for i, feat in enumerate(["mean radius", "mean texture", "mean area"]):
    if i < 2:
        ax = axes[i + 1]
        for label, color in zip(["Malignant", "Benign"], ["#e74c3c", "#2ecc71"]):
            subset = df[df["diagnosis"] == label][feat]
            ax.hist(subset, bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
        ax.set_title(f"Distribution: {feat}")
        ax.set_xlabel(feat)
        ax.set_ylabel("Frequency")
        ax.legend()

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: eda_overview.png")

# 3.6  Correlation heatmap (top 10 correlated with target)
top10 = df.drop(columns=["diagnosis"]).corr()["target"].abs().nlargest(11).index.tolist()
top10.remove("target")

fig, ax = plt.subplots(figsize=(10, 8))
corr_matrix = df[top10].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, ax=ax, linewidths=0.5)
ax.set_title("Correlation Heatmap — Top 10 Features", fontweight="bold")
plt.tight_layout()
plt.savefig("eda_correlation.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: eda_correlation.png")

# 3.7  Box plots for top 4 discriminating features
top4 = ["worst radius", "worst perimeter", "worst area", "mean concave points"]
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, feat in zip(axes, top4):
    df.boxplot(column=feat, by="diagnosis", ax=ax,
               boxprops=dict(color="navy"), medianprops=dict(color="red"))
    ax.set_title(feat)
    ax.set_xlabel("")
plt.suptitle("Box Plots — Top Discriminating Features", fontweight="bold")
plt.tight_layout()
plt.savefig("eda_boxplots.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: eda_boxplots.png")

# Pairplot (worst radius, worst texture, worst perimeter)
pair_feats = ["worst radius", "worst texture", "worst perimeter", "diagnosis"]
g = sns.pairplot(df[pair_feats], hue="diagnosis",
                 palette={"Malignant": "#e74c3c", "Benign": "#2ecc71"},
                 diag_kind="kde", plot_kws={"alpha": 0.5})
g.fig.suptitle("Pairplot — Worst Radius, Texture, Perimeter", y=1.02, fontweight="bold")
plt.savefig("eda_pairplot.png", dpi=120, bbox_inches="tight")
plt.show()
print("Saved: eda_pairplot.png")


# METHODOLOGY


print("METHODOLOGY")


# Train / Test split (80/20, stratified)
X = df[list(data.feature_names)].values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\nTrain size : {X_train.shape[0]}  |  Test size : {X_test.shape[0]}")
print("Features scaled with StandardScaler (zero-mean, unit-variance).")

# Hcollect all results for final comparison
results = {}

def evaluate(name, y_true, y_pred, y_prob=None):
    """Compute and store evaluation metrics."""
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    auc  = roc_auc_score(y_true, y_prob) if y_prob is not None else None
    results[name] = dict(Accuracy=acc, Precision=prec,
                         Recall=rec, F1=f1, AUC=auc,
                         y_pred=y_pred, y_prob=y_prob)
    print(f"\n {name}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    if auc: print(f"  AUC-ROC   : {auc:.4f}")
    return acc, f1


# RANDOM FOREST
print("\n Random Forest")

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=SEED,
    n_jobs=-1
)
rf.fit(X_train_sc, y_train)
rf_pred  = rf.predict(X_test_sc)
rf_prob  = rf.predict_proba(X_test_sc)[:, 1]
evaluate("Random Forest", y_test, rf_pred, rf_prob)

# CV score
cv_rf = cross_val_score(rf, X_train_sc, y_train, cv=5, scoring="f1").mean()
print(f"  5-Fold CV F1 : {cv_rf:.4f}")

# Feature importance
feat_imp = pd.Series(rf.feature_importances_, index=data.feature_names)
top_feat = feat_imp.nlargest(10)

fig, ax = plt.subplots(figsize=(8, 5))
top_feat.sort_values().plot(kind="barh", ax=ax, color="#3498db", edgecolor="black")
ax.set_title("Random Forest — Top 10 Feature Importances", fontweight="bold")
ax.set_xlabel("Mean Decrease in Impurity")
plt.tight_layout()
plt.savefig("rf_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: rf_feature_importance.png")


#  SUPPORT VECTOR MACHINE
print("\n Support Vector Machine")

svm = SVC(C=10, gamma=0.01, kernel="rbf", probability=True, random_state=SEED)
svm.fit(X_train_sc, y_train)
svm_pred = svm.predict(X_test_sc)
svm_prob = svm.predict_proba(X_test_sc)[:, 1]
evaluate("SVM (RBF)", y_test, svm_pred, svm_prob)

cv_svm = cross_val_score(svm, X_train_sc, y_train, cv=5, scoring="f1").mean()
print(f"  5-Fold CV F1 : {cv_svm:.4f}")


# ANN
print("\n ANN")

mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    alpha=0.001,
    learning_rate_init=0.001,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=SEED
)
mlp.fit(X_train_sc, y_train)
mlp_pred = mlp.predict(X_test_sc)
mlp_prob = mlp.predict_proba(X_test_sc)[:, 1]
evaluate("ANN (MLP)", y_test, mlp_pred, mlp_prob)

cv_mlp = cross_val_score(mlp, X_train_sc, y_train, cv=5, scoring="f1").mean()
print(f"  5-Fold CV F1 : {cv_mlp:.4f}")

# Learning curve
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(mlp.loss_curve_, label="Training Loss", color="#e74c3c")
if mlp.validation_scores_ is not None:
    val_loss = [1 - v for v in mlp.validation_scores_]
    ax.plot(val_loss, label="Validation Loss", color="#3498db", linestyle="--")
ax.set_title("ANN — Learning Curve", fontweight="bold")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.legend()
plt.tight_layout()
plt.savefig("ann_learning_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: ann_learning_curve.png")


# TAB TRANSFORMER

print("\n TabTransformer")

X_tr_t = torch.tensor(X_train_sc, dtype=torch.float32)
y_tr_t = torch.tensor(y_train,    dtype=torch.float32)
X_te_t = torch.tensor(X_test_sc,  dtype=torch.float32)
y_te_t = torch.tensor(y_test,     dtype=torch.float32)

train_ds = TensorDataset(X_tr_t, y_tr_t)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

n_features = X_train_sc.shape[1]


class TabTransformer(nn.Module):
    """
    Simplified TabTransformer:
      1. Linear embedding per feature  →  (batch, n_feat, d_model)
      2. N × Transformer encoder layers (multi-head self-attention + FF)
      3. Flatten + MLP classification head
    """
    def __init__(self, n_features, d_model=64, nhead=4, n_layers=3,
                 dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(1, d_model)         # project each scalar feature

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_features * d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x : (batch, n_features)
        x = x.unsqueeze(-1)            # (batch, n_features, 1)
        x = self.embed(x)              # (batch, n_features, d_model)
        x = self.transformer(x)        # (batch, n_features, d_model)
        return self.classifier(x).squeeze(-1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tab_model = TabTransformer(n_features).to(device)

criterion = nn.BCELoss()
optimizer = torch.optim.AdamW(tab_model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

EPOCHS = 150
train_losses, val_accs = [], []

for epoch in range(EPOCHS):
    tab_model.train()
    epoch_loss = 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out  = tab_model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    scheduler.step()
    train_losses.append(epoch_loss / len(train_dl))

    # Validation accuracy on test split
    tab_model.eval()
    with torch.no_grad():
        val_out  = tab_model(X_te_t.to(device))
        val_pred = (val_out.cpu().numpy() > 0.5).astype(int)
        val_accs.append(accuracy_score(y_test, val_pred))

# Final predictions
tab_model.eval()
with torch.no_grad():
    tab_prob  = tab_model(X_te_t.to(device)).cpu().numpy()
tab_pred = (tab_prob > 0.5).astype(int)
evaluate("TabTransformer", y_test, tab_pred, tab_prob)

# Learning curve
fig, ax1 = plt.subplots(figsize=(9, 4))
color1 = "#e74c3c"
ax1.plot(train_losses, color=color1, label="Training Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("BCE Loss", color=color1)
ax1.tick_params(axis="y", labelcolor=color1)

ax2 = ax1.twinx()
color2 = "#2980b9"
ax2.plot(val_accs, color=color2, linestyle="--", label="Test Accuracy")
ax2.set_ylabel("Test Accuracy", color=color2)
ax2.tick_params(axis="y", labelcolor=color2)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
ax1.set_title("TabTransformer — Training Curve", fontweight="bold")
plt.tight_layout()
plt.savefig("tabt_learning_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: tabt_learning_curve.png")


# RESULTS AND EVALUATION

print(" RESULTS AND EVALUATION")


MODEL_NAMES = ["Random Forest", "SVM (RBF)", "ANN (MLP)", "TabTransformer"]

#  Metrics summary table
metrics_df = pd.DataFrame({
    name: {k: round(v, 4) for k, v in results[name].items()
           if k not in ("y_pred", "y_prob")}
    for name in MODEL_NAMES
}).T
print("\nModel Comparison Table:")
print(metrics_df.to_string())
metrics_df.to_csv("model_comparison.csv")
print("Saved: model_comparison.csv")

#  Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")

for ax, name in zip(axes.flatten(), MODEL_NAMES):
    cm = confusion_matrix(y_test, results[name]["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Malignant", "Benign"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_matrices.png")

# ROC curves
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]

for name, col in zip(MODEL_NAMES, colors):
    prob = results[name]["y_prob"]
    if prob is not None:
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = results[name]["AUC"]
        ax.plot(fpr, tpr, lw=2, color=col, label=f"{name} (AUC={auc:.3f})")

ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — All Models", fontweight="bold")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: roc_curves.png")

#  metric comparison
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
x = np.arange(len(metrics_to_plot))
width = 0.2

fig, ax = plt.subplots(figsize=(12, 6))
for i, (name, col) in enumerate(zip(MODEL_NAMES, colors)):
    vals = [results[name].get(m, 0) or 0 for m in metrics_to_plot]
    bars = ax.bar(x + i * width, vals, width, label=name,
                  color=col, edgecolor="black", alpha=0.85)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(metrics_to_plot)
ax.set_ylim(0.88, 1.01)
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison", fontweight="bold")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("metric_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: metric_comparison.png")

# Classification reports
for name in MODEL_NAMES:
    print(f"\n Classification Report: {name} ")
    print(classification_report(y_test, results[name]["y_pred"],
                                target_names=["Malignant", "Benign"]))

# TabTransformer
attention_weights = []

def hook_fn(module, input, output):
    pass

tab_model.eval()
sample = X_te_t[:1].to(device)

with torch.no_grad():
    embedded = tab_model.embed(sample.unsqueeze(-1))
    # Manually pass through the first encoder layer to get attention
    first_layer = tab_model.transformer.layers[0]
    attn_out, attn_w = first_layer.self_attn(
        embedded, embedded, embedded, need_weights=True
    )
    attn_w = attn_w.squeeze(0).cpu().numpy()

fig, ax = plt.subplots(figsize=(10, 8))
feature_labels = [f.replace(" ", "\n") for f in data.feature_names]
sns.heatmap(attn_w, ax=ax, cmap="viridis",
            xticklabels=feature_labels, yticklabels=feature_labels,
            linewidths=0.3, linecolor="gray")
ax.set_title("TabTransformer — Self-Attention Weights (Layer 1, Sample 1)",
             fontweight="bold", pad=12)
plt.xticks(fontsize=6, rotation=90)
plt.yticks(fontsize=6, rotation=0)
plt.tight_layout()
plt.savefig("attention_weights.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: attention_weights.png")


# Summary
print("FINAL SUMMARY")

best = metrics_df["F1"].idxmax()
print(f"Best model by F1-Score : {best}  (F1={metrics_df.loc[best,'F1']:.4f})")
print(f"Best model by AUC      : "
      f"{metrics_df['AUC'].idxmax()}  "
      f"(AUC={metrics_df['AUC'].max():.4f})")
print("\nAll output figures and CSVs saved to the current directory.")

# AGENTIC GENERATIVE AI

print("AGENTIC GENERATIVE AI")


import os
import requests
import numpy as np
from google.colab import userdata

try:
    hf_token = userdata.get('HF_TOKEN')
    os.environ['HF_TOKEN'] = hf_token
    print(" Hugging Face token loaded successfully.\n")

except Exception as e:
    print(" ERROR: Please add HF_TOKEN in Colab Secrets.")
    print(e)

API_URL = "https://router.huggingface.co/v1/chat/completions"

def agentic_llm_clinical_report(patient_id, prediction_prob, feature_data):
    """
    Generates a professional clinical explanation using a Hugging Face LLM.
    """


    prediction_label = "Malignant" if prediction_prob < 0.5 else "Benign"

    confidence = (
        round((1 - prediction_prob) * 100, 2)
        if prediction_prob < 0.5
        else round(prediction_prob * 100, 2)
    )

    mean_radius = feature_data[0]
    mean_texture = feature_data[1]

    system_prompt = """
    You are an expert AI clinical oncology assistant.

    Write ONE concise professional diagnostic paragraph for a doctor.

    Requirements:
    - Mention the patient ID
    - Mention whether the prediction is benign or malignant
    - Mention confidence percentage
    - Mention mean radius and mean texture
    - Explain findings conservatively
    - Recommend clinical correlation
    - Do not invent facts or medical history
    """

    user_prompt = f"""
    Patient ID: {patient_id}
    AI Prediction: {prediction_label}
    Confidence: {confidence}%

    Key Features:
    - Mean Radius: {mean_radius:.2f}
    - Mean Texture: {mean_texture:.2f}
    """
    payload = {
        "model": "HuggingFaceH4/zephyr-7b-beta:featherless-ai",
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "temperature": 0.2,
        "max_tokens": 180
    }

    headers = {
        "Authorization": f"Bearer {os.environ.get('HF_TOKEN')}",
        "Content-Type": "application/json"
    }

    print(f" Communicating with Agentic LLM for {patient_id}...\n")

    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json=payload
        )

        response.raise_for_status()

        output = response.json()

        # Extract Generated Text
        llm_report = output["choices"][0]["message"]["content"].strip()

        final_report = f"""
Patient: {patient_id}
Prediction: {prediction_label} (Confidence: {confidence:.2f}%)
Key Features: Mean Radius = {mean_radius:.2f} | Mean Texture = {mean_texture:.2f}

LLM Clinical Report:
"{llm_report}"
"""

        return final_report

    except Exception as e:

        error_message = f"""
    API ERROR OCCURRED
Details: {e}

Response:
{response.text if 'response' in locals() else 'No response received'}
"""

        return error_message


# TEST THE AGENTIC AI ON A SAMPLE TEST PATIENT

# Select a patient from test set
sid = 0

# Example Patient ID
sample_patient_id = "PT-842517"


sample_prob = mlp_prob[sid]

sample_features = X_test[sid]


report = agentic_llm_clinical_report(
    sample_patient_id,
    sample_prob,
    sample_features
)



print(report)