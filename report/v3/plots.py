from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

p = Path(__file__).parent / "fig"
p.mkdir(exist_ok=True)
df = pd.read_csv(".local-data/processed/images/pet_head_clean_manifest.csv")
t = pd.read_csv(".local-data/processed/text/reviews_clean.csv")
print(
    df.groupby("species").bbox_area_fraction.median(),
    df.breed.value_counts().agg(["min", "max"]),
    df.width.gt(df.height).sum(),
    df.width.eq(df.height).sum(),
)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, data, key, field, scale, label in [
    (ax[0], t, "source", "words", 1, "Длина отзыва, слов"),
    (ax[1], df, "species", "bbox_area_fraction", 100, "Площадь рамки, % кадра"),
]:
    for (name, g), color in zip(data.groupby(key), ["#173e64", "#c55628", "#008575"]):
        a.ecdf(
            g[field] * scale,
            label={"cat": "Кошки", "dog": "Собаки"}.get(name, name.upper()),
            color=color,
            lw=2,
        )
    a.set_xlabel(label)
    a.set_ylabel("Накопленная доля")
    a.legend()
    a.grid(alpha=0.22)
fig.tight_layout()
fig.savefig(p / "eda.png", dpi=200)
rows = []
for task in ["text", "images"]:
    lines = (
        Path("results", task, "comparison", "README.md").read_text("utf8").splitlines()
    )
    rows.append(
        [
            [s.strip() for s in l.split("|")[1:-1]]
            for l in lines
            if l.startswith("| ") and "0," in l
        ]
    )
fig, axes = plt.subplots(
    1, 3, figsize=(11, 4), gridspec_kw={"width_ratios": [1.1, 1, 1]}
)
for a, data, title in zip(
    axes,
    [
        [r[5] for r in rows[0][:6]],
        [r[5] for r in rows[0][6:12]],
        [r[6] for r in rows[1][:6]],
    ],
    ["Регрессия · F1", "CatBoost · F1", "YOLO11n · mAP50–95"],
):
    v = [
        100 * (float(x.replace(",", ".")) - float(data[0].replace(",", ".")))
        for x in data
    ]
    a.barh(
        range(6), v, color=["#173e64" if y >= 0 else "#be522a" for y in v], height=0.52
    )
    a.axvline(0, color="#657786", lw=0.8)
    a.set_yticks(
        range(6),
        [
            "1. База",
            "2. Ручные",
            "3. Большой синтез",
            "4. Оба, большой",
            "5. Малый синтез",
            "6. Оба, малый",
        ]
        if a == axes[0]
        else range(1, 7),
    )
    a.invert_yaxis()
    a.set_xlim(min(v) - 1.4, max(v) + 1.55)
    for i, y in enumerate(v):
        a.text(
            y + (0.1 if y >= 0 else -0.1),
            i,
            f"{y:+.2f}".replace(".", ",") if i else "0",
            ha="left" if y >= 0 else "right",
            va="center",
            fontsize=10,
        )
    a.set_title(title)
    a.set_xlabel("Изменение, п. п.")
    for sp in a.spines.values():
        sp.set_visible(False)
fig.tight_layout()
fig.savefig(p / "effects.png", dpi=200)
