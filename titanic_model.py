"""Titanic survival pipeline.

Why this exists in this shape:
- Earlier version scored 0.84 locally but only 0.77 on Kaggle, because the
  trained Random Forest was effectively predicting Sex with noise on top
  (94% agreement with the trivial "all women survive" baseline).
- Fixes here: richer feature engineering (deck, ticket-group, fare-per-person,
  title-stratified age imputation, Sex*Pclass interaction, woman-child-group
  survival rate), gradient boosting + RF + logistic-regression soft voting,
  seed-averaged final predictions, and honest fold-safe CV evaluation.
"""

import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

TITLE_MAP = {
    "Mr": "Mr",
    "Miss": "Miss",
    "Mrs": "Mrs",
    "Master": "Master",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Royalty",
    "Countess": "Royalty",
    "Sir": "Royalty",
    "Jonkheer": "Royalty",
    "Don": "Royalty",
    "Dona": "Royalty",
    "Dr": "Officer",
    "Rev": "Officer",
    "Col": "Officer",
    "Major": "Officer",
    "Capt": "Officer",
}


def extract_title(name: str) -> str:
    match = re.search(r" ([A-Za-z]+)\.", name)
    raw = match.group(1) if match else "Unknown"
    return TITLE_MAP.get(raw, "Rare")


def extract_last_name(name: str) -> str:
    return name.split(",")[0].strip().lower()


def extract_deck(cabin) -> str:
    if pd.isna(cabin):
        return "U"
    return cabin[0]


def build_static_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Static (target-independent) feature engineering.

    Combining train+test here is fine: nothing on this path looks at Survived.
    Group-survival-based features are added separately in `add_wcg_feature` so
    they can be fitted per-CV-fold.
    """
    test_ids = test_df["PassengerId"].copy()
    train_df = train_df.copy()
    test_df = test_df.copy()
    test_df["Survived"] = np.nan

    df = pd.concat([train_df, test_df], ignore_index=True, sort=False)

    df["Title"] = df["Name"].apply(extract_title)
    df["LastName"] = df["Name"].apply(extract_last_name)
    df["Deck"] = df["Cabin"].apply(extract_deck)
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["NameLen"] = df["Name"].str.len()

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["FamilyBucket"] = pd.cut(
        df["FamilySize"], bins=[0, 1, 4, 100], labels=["Solo", "Small", "Large"]
    ).astype(str)

    df["TicketGroupSize"] = df.groupby("Ticket")["PassengerId"].transform("count")

    df["Fare"] = df.groupby(["Pclass", "Embarked"])["Fare"].transform(
        lambda s: s.fillna(s.median())
    )
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["FarePerPerson"] = df["Fare"] / df["TicketGroupSize"]
    df["FareBin"] = pd.qcut(df["FarePerPerson"].rank(method="first"), 5, labels=False)

    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode().iloc[0])

    age_med = df.groupby(["Title", "Pclass"])["Age"].transform("median")
    df["Age"] = df["Age"].fillna(age_med)
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["AgeBin"] = pd.qcut(df["Age"].rank(method="first"), 5, labels=False)
    df["IsChild"] = (df["Age"] < 16).astype(int)

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1}).astype(int)
    df["Sex_Pclass"] = df["Sex"].astype(str) + "_" + df["Pclass"].astype(str)

    df["GroupKey"] = df["LastName"] + "_" + df["Ticket"].astype(str)

    cat_cols = ["Embarked", "Title", "Deck", "FamilyBucket", "Sex_Pclass"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=False)

    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(np.int8)

    return df, test_ids


def add_wcg_feature(
    df: pd.DataFrame, train_idx: np.ndarray
) -> pd.DataFrame:
    """Woman-Child-Group survival-rate feature (Chris Deotte's idea).

    For each GroupKey (lastname + ticket), compute the mean Survived among
    women+children using ONLY rows whose dataframe index is in `train_idx`.
    For rows in `train_idx` that are themselves W/C, use leave-one-out so the
    feature does not trivially recover the label.

    Pass `train_idx` = indices of training rows in the current fold to avoid
    leaking validation labels into the feature.
    """
    df = df.copy()
    is_wc = (df["Sex"] == 1) | (df["IsChild"] == 1)

    train_mask = np.zeros(len(df), dtype=bool)
    train_mask[train_idx] = True
    survived = df["Survived"].values

    wc_train_mask = is_wc.values & train_mask & ~np.isnan(survived)
    sum_per_group = (
        pd.Series(np.where(wc_train_mask, survived, 0.0))
        .groupby(df["GroupKey"].values)
        .sum()
    )
    cnt_per_group = (
        pd.Series(wc_train_mask.astype(float))
        .groupby(df["GroupKey"].values)
        .sum()
    )

    sum_map = df["GroupKey"].map(sum_per_group).fillna(0.0).values
    cnt_map = df["GroupKey"].map(cnt_per_group).fillna(0.0).values

    self_sum = np.where(wc_train_mask, np.nan_to_num(survived), 0.0)
    self_cnt = wc_train_mask.astype(float)
    adj_sum = sum_map - self_sum
    adj_cnt = cnt_map - self_cnt

    overall = float(np.nanmean(survived[wc_train_mask])) if wc_train_mask.any() else 0.5
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(adj_cnt > 0, adj_sum / adj_cnt, overall)

    df["WCG_Rate"] = rate
    df["WCG_HasInfo"] = (adj_cnt > 0).astype(np.int8)
    return df


def to_model_matrix(df: pd.DataFrame):
    """Drop bookkeeping columns and split back into train/test matrices."""
    drop_cols = ["PassengerId", "Name", "Ticket", "Cabin", "LastName", "GroupKey"]
    df = df.drop(columns=drop_cols)
    train = df[df["Survived"].notna()].copy()
    test = df[df["Survived"].isna()].copy()
    test = test.drop(columns=["Survived"])
    y = train["Survived"].astype(int)
    X = train.drop(columns=["Survived"])
    X_test = test[X.columns]
    return X, y, X_test


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_estimators(random_state: int = 42):
    gb = GradientBoostingClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=8,
        subsample=0.9,
        random_state=random_state,
    )
    rf = RandomForestClassifier(
        n_estimators=600,
        max_depth=7,
        min_samples_leaf=3,
        min_samples_split=8,
        max_features="sqrt",
        n_jobs=-1,
        random_state=random_state,
    )
    lr = Pipeline(
        steps=[
            ("var", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.5,
                    max_iter=2000,
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )
    return gb, rf, lr


def make_voting(random_state: int = 42):
    gb, rf, lr = build_estimators(random_state)
    return VotingClassifier(
        estimators=[("gb", gb), ("rf", rf), ("lr", lr)],
        voting="soft",
        weights=[2, 2, 1],
    )


# ---------------------------------------------------------------------------
# Fold-safe cross-validation
# ---------------------------------------------------------------------------


def fold_safe_cv(df: pd.DataFrame, n_splits: int = 5, seeds=(42, 7, 2024)):
    """Compute the WCG feature inside each fold so OOF accuracy is honest.

    Returns (per-model accuracies, oof predictions of the voting ensemble for
    seed=42).
    """
    train_indices_in_df = df.index[df["Survived"].notna()].to_numpy()
    y_all = df.loc[train_indices_in_df, "Survived"].astype(int).to_numpy()

    per_model_seed_scores = {"GB": [], "RF": [], "LR": [], "Voting": []}
    oof_preds_seed42 = None

    for s in seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=s)
        seed_scores = {k: [] for k in per_model_seed_scores}
        if s == 42:
            oof = np.zeros(len(train_indices_in_df), dtype=int)

        for fold_train_pos, fold_val_pos in skf.split(train_indices_in_df, y_all):
            df_train_idx = train_indices_in_df[fold_train_pos]
            df_val_idx = train_indices_in_df[fold_val_pos]

            # Hide validation labels from feature engineering by passing only
            # fold_train indices to WCG.
            df_fold = df.copy()
            # Stash and blank out validation Survived so WCG cannot see them
            df_fold.loc[df_val_idx, "Survived"] = np.nan
            df_fold = add_wcg_feature(df_fold, train_idx=df_train_idx)
            # Restore validation labels for slicing (model still won't see them)
            df_fold.loc[df_val_idx, "Survived"] = df.loc[df_val_idx, "Survived"].values

            X, y, _ = to_model_matrix(df_fold)
            # X is indexed by the (preserved) original index — use that.
            X_train = X.loc[df_train_idx]
            y_train = y.loc[df_train_idx]
            X_val = X.loc[df_val_idx]
            y_val = y.loc[df_val_idx]

            gb, rf, lr = build_estimators(s)
            voting = make_voting(s)

            for name, model in [("GB", gb), ("RF", rf), ("LR", lr), ("Voting", voting)]:
                model.fit(X_train, y_train)
                pred = model.predict(X_val)
                seed_scores[name].append((pred == y_val.values).mean())
                if s == 42 and name == "Voting":
                    oof[fold_val_pos] = pred

        for name in per_model_seed_scores:
            per_model_seed_scores[name].append(float(np.mean(seed_scores[name])))

        if s == 42:
            oof_preds_seed42 = oof

    summary = {
        name: (float(np.mean(scores)), float(np.std(scores)))
        for name, scores in per_model_seed_scores.items()
    }
    oof_acc = float((oof_preds_seed42 == y_all).mean())
    return summary, oof_acc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("Loading data...")
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")

    print("Engineering static features...")
    df, test_ids = build_static_features(train_df, test_df)
    print(f"  combined shape: {df.shape}")

    print("Cross-validating (fold-safe WCG, 3 seeds x 5 folds)...")
    summary, oof_acc = fold_safe_cv(df)
    for name, (mean, std) in summary.items():
        print(f"  {name:7s}  acc = {mean:.4f}  (seed-std {std:.4f})")
    print(f"  Voting OOF (seed=42, honest)  acc = {oof_acc:.4f}")

    # Final: compute WCG using ALL training rows, fit ensemble across seeds,
    # average probabilities for stable test predictions.
    print("\nFitting final ensemble on full train and predicting test...")
    train_idx_all = df.index[df["Survived"].notna()].to_numpy()
    df_full = add_wcg_feature(df, train_idx=train_idx_all)
    X_train, y_train, X_test = to_model_matrix(df_full)
    print(f"  feature matrix: train={X_train.shape}, test={X_test.shape}")

    seeds = [42, 7, 2024, 1337, 11]
    probs = np.zeros(len(X_test))
    for s in seeds:
        model = make_voting(s)
        model.fit(X_train, y_train)
        probs += model.predict_proba(X_test)[:, 1]
    probs /= len(seeds)
    predictions = (probs >= 0.5).astype(int)

    submission = pd.DataFrame(
        {"PassengerId": test_ids.values, "Survived": predictions}
    )
    submission.to_csv("submission.csv", index=False)

    sex_baseline = (test_df["Sex"] == "female").astype(int).values
    agree = float((submission["Survived"].values == sex_baseline).mean())
    print(
        f"  predicted survival rate = {predictions.mean():.4f}, "
        f"agreement with sex-only baseline = {agree:.4f}"
    )
    print("Submission saved to 'submission.csv'")


if __name__ == "__main__":
    main()
