"""Run from repository root with the cleaned UCI file produced by 01."""

import json, random, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, t
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

out = Path(__file__).parent


def load_data(path):
    uci = pd.read_csv(path)
    df = pd.read_csv("data/text/uci_split_seed42.csv").merge(
        uci[["id", "text"]], validate="1:1"
    )
    assert len(df) == 2979

    def norm(x):
        return " ".join(re.findall(r"\w+", x.casefold()))

    test = df[df.split == "test"]
    held = set(df[df.split != "train"].text.map(norm))
    train = df[(df.split == "train") & ~df.text.map(norm).isin(held)].reset_index(
        drop=True
    )
    manual = pd.read_json("annotation/text/manual_text_agreed_112.json")
    syn = pd.read_json("data/text/synthetic/draft_codex.json")
    assert not held.intersection(pd.concat([manual, syn]).text.map(norm))
    assert (len(train), len(test), len(manual), len(syn)) == (2379, 299, 112, 3000)
    small = pd.concat(
        [
            syn[syn.label == i]
            .sort_values("id")
            .sample(n=int((manual.label == i).sum()), random_state=42 + i)
            for i in [0, 1]
        ],
        ignore_index=True,
    )
    return df, train, test, manual, syn, small


def score(model, x, y):
    return f1_score(y, model.predict(x), average="macro")


if __name__ == "__main__":
    df, train, test, manual, syn, small = load_data(
        sys.argv[1]
        if len(sys.argv) > 1
        else ".local-data/processed/text/reviews_clean.csv"
    )
    (out / "sample112.json").write_text(json.dumps(small.id.tolist(), indent=1))
    lengths = [x.text.str.split().str.len() for x in [train, syn, manual]]
    print([x.describe().round(2).tolist() for x in lengths])
    print(ks_2samp(*lengths[:2]), mannwhitneyu(*lengths[:2]))
    rng = random.Random(42)

    def disturb(x):
        return re.sub(
            "[a-zA-Z]{4,}",
            lambda m: m[0][0] + m[0][2] + m[0][1] + m[0][3:]
            if rng.random() < 0.3
            else m[0],
            x,
        )

    noise = test.text.map(disturb)
    print("changed", sum(noise != test.text))
    folds = list(
        StratifiedKFold(5, shuffle=True, random_state=42).split(
            train, train.source + train.label.astype(str)
        )
    )
    rows = []
    with threadpool_limits(limits=1):
        for name, extra in zip(
            ["B", "M", "S112", "M+S112", "S3000", "M+S3000"],
            [[], [manual], [small], [manual, small], [syn], [manual, syn]],
        ):

            def fit(base):
                data = pd.concat([base, *extra])
                return make_pipeline(
                    TfidfVectorizer(ngram_range=(1, 2)),
                    LogisticRegression(max_iter=1000, random_state=42),
                ).fit(data.text, data.label)

            start = time.perf_counter()
            model = fit(train)
            elapsed = time.perf_counter() - start
            f = score(model, test.text, test.label)
            g = score(model, noise, test.label)
            cv = [
                score(fit(train.iloc[a]), train.text.iloc[b], train.label.iloc[b])
                for a, b in folds
            ]
            mean = np.mean(cv)
            std = np.std(cv, ddof=1)
            half = t.ppf(0.975, 4) * std / np.sqrt(5)
            rows.append(
                [
                    name,
                    accuracy_score(test.label, model.predict(test.text)),
                    roc_auc_score(test.label, model.predict_proba(test.text)[:, 1]),
                    len(train) + sum(map(len, extra)),
                    f,
                    g,
                    g - f,
                    elapsed,
                    *cv,
                    mean,
                    std,
                    mean - half,
                    mean + half,
                ]
            )
    result = pd.DataFrame(
        rows,
        columns="variant accuracy auc n test noise delta fit_sec fold1 fold2 fold3 fold4 fold5 mean sd low high".split(),
    )
    print(result.round(4).to_string(index=False))
    result.to_csv(out / "text_robustness.csv", index=False)
