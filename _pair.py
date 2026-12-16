import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from src import uncertainty as U

NAMES = ["sea", "oil", "lookalike", "ship", "land"]


def iou(m, k):
    tp = m[k, k]
    row, col = m[k].sum(), m[:, k].sum()
    return tp / max(row + col - tp, 1)


def fix_pair(m, truth, pred):
    x = m[truth, pred]
    m2 = m.copy()
    m2[truth, pred] -= x
    m2[truth, truth] += x
    return m2


print("=== what one confusion block costs (m4dval runs, test split) ===")
for seed in (42, 1, 2):
    m = np.load(f"runs/m4dval_unetpp_r34_seed{seed}/eval_test/confusion_test.npy").astype(np.int64)
    base = [iou(m, k) for k in range(5)]
    print(f"seed {seed}: mIoU={100*np.mean(base):.2f}  sea={100*base[0]:.2f} oil={100*base[1]:.2f} "
          f"LK={100*base[2]:.2f}")
    for truth, pred in ((1, 2), (1, 0), (0, 2), (2, 0), (2, 1)):
        m2 = fix_pair(m, truth, pred)
        after = [iou(m2, k) for k in range(5)]
        touched = {truth, pred}
        detail = "  ".join(f"{NAMES[k]} {100*base[k]:.2f}->{100*after[k]:.2f}" for k in sorted(touched))
        print(f"   fix {NAMES[truth]}->{NAMES[pred]:9s} ({m[truth, pred]:>9,} px): {detail}"
              f"  | mIoU {100*np.mean(base):.2f}->{100*np.mean(after):.2f}")
    print(f"   fix all oil misses      ({m[1].sum()-m[1,1]:>9,} px): oil {100*base[1]:.2f}->"
          f"{100*(m[1].sum()/max(m[1].sum()+m[:,1].sum()-m[1,1],1)):.2f}")

print()
print("=== which oil objects get eaten, and by what (seed 42) ===")
d = Path("runs/m4dval_unetpp_r34_seed42/eval_test/probs")
rows = []
for sid in U.payload_ids(d):
    p = U.load_payload(U.payload_path(d, sid), with_image=True)
    target, pred = p["target"], p["probs"].argmax(0)
    labels, count = U.label_components(target == 1)
    if count == 0:
        continue
    for row in U.object_table(labels, count, fields={"grade": U.gradient_magnitude(p["image"])}, min_area=50):
        mask = labels == row["label"]
        wrong = mask & (pred != 1)
        if not wrong.any():
            partner = "none"
        else:
            partners = np.bincount(pred[wrong], minlength=5)
            partner = NAMES[int(partners.argmax())]
        rows.append({"sample_id": sid, "area_px": row["area_px"], "wrong_frac": wrong.sum() / row["area_px"],
                     "partner": partner, "contrast": row["grade"]})
areas = np.array([r["area_px"] for r in rows])
print(f"{len(rows)} ground-truth oil objects (>=50 px), {areas.sum():,} px; "
      f"median area {np.median(areas):.0f} px")
for partner in ("lookalike", "sea", "none"):
    group = [r for r in rows if r["partner"] == partner]
    if not group:
        continue
    print(f"   dominant partner {partner:9s}: {len(group):4d} objects, {sum(r['area_px'] for r in group):>9,} px, "
          f"median wrong frac {np.median([r['wrong_frac'] for r in group]):.3f}")
print()
bins = [(50, 200), (200, 1000), (1000, 5000), (5000, 10**9)]
for low, high in bins:
    group = [r for r in rows if low <= r["area_px"] < high]
    if not group:
        continue
    small = [r for r in group if r["area_px"] <= np.median(areas)]
    print(f"   area {low}-{high if high < 10**9 else 'inf':>5}: {len(group):4d} objects | "
          f"mean wrong frac {np.mean([r['wrong_frac'] for r in group]):.3f} | "
          f"share painted LK {np.mean([r['partner'] == 'lookalike' for r in group]):.2f} | "
          f"share painted sea {np.mean([r['partner'] == 'sea' for r in group]):.2f}")
worst = sorted(rows, key=lambda r: r["wrong_frac"] * r["area_px"], reverse=True)[:8]
print("   worst oil objects (sample, area, wrong frac, partner):")
for r in worst:
    print(f"      {r['sample_id']} {r['area_px']:>7,} px  wrong {r['wrong_frac']:.2f}  -> {r['partner']}")
