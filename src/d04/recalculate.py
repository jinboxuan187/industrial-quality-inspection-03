import argparse, csv, json
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv_path")
    a = p.parse_args()
    with open(a.csv_path, encoding="utf-8-sig", newline="") as f:
        r = list(csv.DictReader(f))
    y = np.array([int(x["label"]) for x in r])
    s = np.array([float(x["anomaly_score"]) for x in r])
    z = s >= 0.5
    print(
        json.dumps(
            {
                "n": len(y),
                "AUROC": roc_auc_score(y, s),
                "AUPRC": average_precision_score(y, s),
                "F1": f1_score(y, z, zero_division=0),
                "Recall": recall_score(y, z, zero_division=0),
                "Precision": precision_score(y, z, zero_division=0),
                "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y, z, labels=[0, 1])
                .ravel()
                .tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
