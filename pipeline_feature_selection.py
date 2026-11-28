"""Sequential feature selection and comparison of subsets."""
import json
import pandas as pd
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate

from pipeline_config import DATA, SELECTED_JSON, TRAIN_CSV, TEST_CSV, RANDOM_STATE


def run_sfs(Xtr, y_train, cv=None):
    cv = cv or KFold(5, shuffle=True, random_state=RANDOM_STATE)
    fwd = SequentialFeatureSelector(LinearRegression(), n_features_to_select="auto",
                                    tol=0.001, direction="forward", scoring="r2",
                                    cv=cv).fit(Xtr, y_train)
    bwd = SequentialFeatureSelector(LinearRegression(), n_features_to_select="auto",
                                    tol=-0.001, direction="backward", scoring="r2",
                                    cv=cv).fit(Xtr, y_train)
    fwd_cols = Xtr.columns[fwd.get_support()].tolist()
    bwd_cols = Xtr.columns[bwd.get_support()].tolist()
    both = [c for c in fwd_cols if c in bwd_cols]
    union = sorted(set(fwd_cols) | set(bwd_cols), key=list(Xtr.columns).index)
    return {"forward": fwd_cols, "backward": bwd_cols, "both": both, "union": union}


def compare_subsets(Xtr, y_train, subsets, cv=None):
    cv = cv or KFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, cols in subsets.items():
        res = cross_validate(Ridge(alpha=1.0), Xtr[cols], y_train, cv=cv,
                             scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
        rows.append({"subset": name, "n_features": len(cols),
                     "cv_r2_mean": res["test_r2"].mean(),
                     "cv_r2_std": res["test_r2"].std(),
                     "cv_rmse_log": -res["test_rmse"].mean()})
    return pd.DataFrame(rows).set_index("subset")


def choose_and_persist(Xtr, Xte, y_train, y_test, subsets, comparison):
    best = comparison.sort_values(["cv_r2_mean", "n_features"],
                                  ascending=[False, True]).index[0]
    selected = subsets[best]
    Xtr_sel, Xte_sel = Xtr[selected], Xte[selected]
    SELECTED_JSON.write_text(json.dumps(selected, indent=1))
    pd.concat([Xtr_sel, y_train.rename("log_revenue")], axis=1).to_csv(TRAIN_CSV, index=False)
    pd.concat([Xte_sel, y_test.rename("log_revenue")], axis=1).to_csv(TEST_CSV, index=False)
    return best, selected, Xtr_sel, Xte_sel