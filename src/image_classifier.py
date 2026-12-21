"""Model 4: predict an expense's category from a photo of the thing bought (instead of its title).

Transfer learning: MobileNetV2, a convolutional network pre-trained on ImageNet (1.2M photos, 1000 classes),
recognises what is in the picture ("pizza", "cab", "cellular phone", ...). Each ImageNet class that means
something in our expense data is mapped to one of our three categories, and the category score is the sum of the
network's probabilities over its classes. No training on our side: we have no labelled photos of expenses, so a
network that already knows 1000 everyday objects is the practical choice.

    input : a photo (any size, JPEG/PNG; from the camera, the gallery or saved from Google)
    output: category, confidence, a suggested title (e.g. "Pizza") and the network's top guesses

Usage:  python src/image_classifier.py photo1.jpg photo2.png ...
"""
import io
import json
import sys

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from data import CATEGORIES

IMG_SIZE = 224
MIN_COVERAGE = 0.20   # below this much probability on mapped classes the photo is "not sure"

# ImageNet class index -> our category. Chosen to match what the dataset files under each category
# (e.g. groceries, clothes, haircut, recharge and medicine are "Bills & Fees" in this data).
_FOOD = [
    *range(923, 958), *range(959, 970),           # plate, dishes, fruit and vegetables, pizza, burrito, espresso, cup, ...
    987, 998,                                      # corn, ear of corn
    415, 509, 762,                                 # bakery, confectionery, restaurant
    440, 441, 504, 505, 550, 572, 737, 898, 901, 907,   # bottles, glasses and mugs
    809, 813, 910, 659, 567, 909,                  # soup bowl, spatula, wooden spoon, mixing bowl, frying pan, wok
]
_TRANSPORT = [
    404, 407, 408, 436, 444, 466, 468, 475, 479, 511, 535, 547, 565, 571, 573, 575, 581, 603, 609, 612,
    627, 654, 656, 661, 665, 670, 671, 675, 685, 686, 704, 705, 717, 734, 751, 757, 779, 785, 817, 829,
    864, 867, 870, 874, 877, 919, 920, 518,
]
_BILLS = [
    487, 528, 707, 620, 527, 590, 664, 782, 851, 662, 916, 549, 480, 893, 719, 771,   # phone, computer, TV, money
    720, 648, 845, 823, 419,                                                       # medicine
    424, 423, 585, 631, 711, 629, 838, 804, 999, 700,                              # haircut, toiletries
    760, 651, 534, 897, 545, 811, 753, 846, 844, 882, 606,                         # appliances, electricity
    742, 713, 508, 673, 921, 917, 681, 446, 418, 563, 709,                         # printing, books, stationery
    498, 605, 632, 754, 761,                                                       # cinema, music, remote
    582, 790, 791, 728,                                                            # grocery store, basket, cart, bag
    474, 608, 610, 834, 841, 770, 774, 806, 414, 748, 869, 655, 578, 399,          # clothes, shoes, bags
    422, 543,                                                                      # gym: barbell, dumbbell
]
CLASS_TO_CAT = {**{i: "Bills & Fees" for i in _BILLS}, **{i: "Food & Drinks" for i in _FOOD},
                **{i: "Transport" for i in _TRANSPORT}}


def _imagenet_names():
    path = tf.keras.utils.get_file(
        "imagenet_class_index.json",
        "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json")
    with open(path) as f:
        return [v[1].replace("_", " ") for _, v in sorted(json.load(f).items(), key=lambda kv: int(kv[0]))]


def load_image(data: bytes) -> np.ndarray:
    """Preprocessing: fix phone rotation, RGB, centre square crop, 224x224, scale pixels to [-1, 1]."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype="float32")
    return tf.keras.applications.mobilenet_v2.preprocess_input(x)


class ImagePredictor:
    def __init__(self):
        # Weights (~14 MB) are downloaded once to ~/.keras and reused afterwards.
        self.model = tf.keras.applications.MobileNetV2(weights="imagenet")
        self.names = _imagenet_names()
        self.cat_idx = {c: np.array([i for i, cc in CLASS_TO_CAT.items() if cc == c]) for c in CATEGORIES}

    def predict(self, data: bytes) -> dict:
        p = self.model.predict(load_image(data)[None], verbose=0)[0]
        scores = {c: float(p[idx].sum()) for c, idx in self.cat_idx.items()}
        coverage = sum(scores.values())
        cat = max(scores, key=scores.get)
        best = self.cat_idx[cat][p[self.cat_idx[cat]].argmax()]
        top = p.argsort()[::-1][:3]
        return {
            "category": cat,
            "confidence": round(scores[cat] / coverage, 4) if coverage else 0.0,
            "title": self.names[best][:1].upper() + self.names[best][1:],
            "sure": coverage >= MIN_COVERAGE,
            "coverage": round(coverage, 4),
            "scores": {c: round(s / coverage, 4) if coverage else 0.0 for c, s in scores.items()},
            "top": [{"label": self.names[i], "prob": round(float(p[i]), 4), "category": CLASS_TO_CAT.get(int(i))}
                    for i in top],
        }


if __name__ == "__main__":
    pred = ImagePredictor()
    for path in sys.argv[1:]:
        with open(path, "rb") as f:
            r = pred.predict(f.read())
        print(f"{path}: {r['category']} ({r['confidence']:.0%}{'' if r['sure'] else ', not sure'}) "
              f"title={r['title']!r}  top={[(t['label'], t['prob']) for t in r['top']]}")
