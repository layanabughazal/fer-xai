"""Print the tag with the highest VALIDATION macro-F1.   python -m src.pick_best tagA tagB ..."""
import json, os, sys

scores = {t: json.load(open(os.path.join("runs", t, "summary.json")))["val_macro_f1"] for t in sys.argv[1:]}
print(max(scores, key=scores.get))
