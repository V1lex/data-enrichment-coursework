from pathlib import Path
import json
from collections import Counter


def box(task):
    v = task["annotations"][0]["result"][0]["value"]
    return [v["x"], v["y"], v["x"] + v["width"], v["y"] + v["height"]]


a, b, c = [
    json.loads(
        Path("annotation/images/annotations_" + name + ".json").read_text("utf8")
    )
    for name in ["A1", "A2", "final"]
]


def area(z):
    return max(0, z[2] - z[0]) * max(0, z[3] - z[1])


for row in c:
    x, y = [box(next(t for t in s if row["id"] in str(t["data"]))) for s in [a, b]]
    inter = area([f(u, v) for f, u, v in zip([max, max, min, min], x, y)])
    iou = inter / (area(x) + area(y) - inter)
    assert abs(iou - row["iou_A1_A2"]) < 1e-6
    expected = [(u + v) / 2 for u, v in zip(x, y)] if iou > 0.9 else x
    assert (
        max(abs(u - v) for u, v in zip(expected, row["bbox_percent_xyxy"].values()))
        < 1e-6
    )
    if row["id"].startswith(("cat_002", "dog_046")):
        print(row["id"], [[round(t, 2) for t in z] for z in [x, y, expected]])
print(Counter(r["selection_method"] for r in c))
