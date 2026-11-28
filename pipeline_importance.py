"""Feature importance: native (tree/linear) and permutation importance."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from pipeline_config import PLOT_RC, RANDOM_STATE


def compute(final_pipe, selected, X_test, y_test):
    final_model = final_pipe.named_steps["model"]
    if hasattr(final_model, "feature_importances_"):
        native = pd.Series(final_model.feature_importances_, index=selected)
        native_label = "Impurity-based importance"
    else:
        native = pd.Series(final_model.coef_, index=selected)
        native_label = "Coefficient (standardised features)"
    native = native.reindex(native.abs().sort_values(ascending=False).index).head(12)

    pi = permutation_importance(final_pipe, X_test, y_test,
                                scoring="neg_root_mean_squared_error",
                                n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
    perm = pd.DataFrame({"mean": pi.importances_mean,
                         "std": pi.importances_std},
                        index=X_test.columns).sort_values("mean", ascending=False).head(10)
    return native, native_label, perm


def plot(native, native_label, perm):
    plt.rcParams.update(PLOT_RC)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    native.iloc[::-1].plot.barh(ax=axes[0], color="#4C72B0")
    axes[0].set_title(native_label)
    axes[1].barh(perm.index[::-1], perm["mean"][::-1],
                 xerr=perm["std"][::-1], color="#C44E52")
    axes[1].set_title("Permutation importance on the TEST set")
    plt.tight_layout()
    return fig