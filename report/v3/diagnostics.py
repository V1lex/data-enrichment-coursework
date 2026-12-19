import sys
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss
from catboost import CatBoostClassifier
import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.simplefilter("ignore", ConvergenceWarning)
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from check_text import load_data, score, out

(out / "fig").mkdir(exist_ok=True)
df, train, test, manual, syn, small = load_data(
    sys.argv[1] if len(sys.argv) > 1 else ".local-data/processed/text/reviews_clean.csv"
)
val = df[df.split == "validation"]
fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex="col", sharey="col")
records = []
with threadpool_limits(limits=1):
    for j, extra in enumerate(
        [[], [manual], [syn], [manual, syn], [small], [manual, small]], 1
    ):
        frame = pd.concat([train, *extra], ignore_index=True)
        tf = TfidfVectorizer(ngram_range=(1, 2))
        X = tf.fit_transform(frame.text)
        V = tf.transform(val.text)
        cb = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.1,
            loss_function="Logloss",
            random_seed=42,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        )
        cb.fit(frame[["text"]], frame.label, text_features=["text"])
        for c, steps in enumerate(
            [
                [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30],
                list(range(1, 501, 5)) + [500],
            ]
        ):
            if c:
                curves = [
                    [
                        log_loss(y, pr)
                        for pr in cb.staged_predict_proba(
                            x[["text"]], eval_period=5, thread_count=4
                        )
                    ]
                    for x, y in [(frame, frame.label), (val, val.label)]
                ]
                steps = list(range(5, 501, 5))
                print(j, "CB", score(cb, test[["text"]], test.label), flush=True)
            else:
                curves = [[], []]
                for k in steps:
                    m = LogisticRegression(max_iter=k, random_state=42).fit(
                        X, frame.label
                    )
                    for a, x, y in [(0, X, frame.label), (1, V, val.label)]:
                        curves[a].append(log_loss(y, m.predict_proba(x)))
            for k, t, v in zip(steps, *curves):
                records.append([j, c, k, t, v])
            for a in range(2):
                ax = axes[a, c]
                ax.plot(
                    steps,
                    curves[a],
                    label=str(j),
                    color=[
                        "#1b3856",
                        "#ba4d24",
                        "#0b887a",
                        "#8754b3",
                        "#bc8724",
                        "#d44074",
                    ][j - 1],
                    ls="--" if j in [4, 6] else "-",
                    lw=1.6,
                )
                ax.grid(alpha=0.22)
                ax.set_title(
                    ["Логистическая регрессия", "CatBoost"][c]
                    + " · "
                    + ["обучение", "валидация"][a]
                )
                if not c:
                    ax.set_ylabel("Log loss")
                if a:
                    ax.set_xlabel(["Лимит итераций", "Число деревьев"][c])
fig.legend(
    *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=6, title="Вариант"
)
fig.tight_layout(rect=(0, 0.10, 1, 1))
fig.savefig(out / "fig/text_loss.png", dpi=180)
pd.DataFrame(
    records, columns=["variant", "model", "step", "train", "validation"]
).to_csv(out / "loss.csv", index=False)
