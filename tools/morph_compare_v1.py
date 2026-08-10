import sys
import pandas as pd
import numpy as np
from PIL import Image
sys.path.insert(0, "/root/code/ascr")
from dmgr_medical.evaluation.fp_stratification import appearance_descriptors
from skimage.filters import frangi

def line_descriptors(crop):
    unit = crop.astype(np.float32) / 255.0
    resp = frangi(unit, sigmas=(1, 2, 3), black_ridges=False)
    return {"frangi_p95": float(np.quantile(resp, 0.95)), "frangi_max": float(np.max(resp))}

def extract_crop(img, mask=None, patch=80):
    if mask is not None:
        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            cy, cx = img.shape[0]//2, img.shape[1]//2
        else:
            cy, cx = int((ys.min()+ys.max())/2), int((xs.min()+xs.max())/2)
    else:
        cy, cx = img.shape[0]//2, img.shape[1]//2
    half = patch//2
    top = min(max(cy-half,0), img.shape[0]-patch)
    left = min(max(cx-half,0), img.shape[1]-patch)
    return img[top:top+patch, left:left+patch]

def feats(img_path, mask_path):
    img = np.array(Image.open(img_path).convert("L"))
    mask = np.array(Image.open(mask_path).convert("L")) if mask_path else None
    crop = extract_crop(img, mask)
    return {**line_descriptors(crop), **appearance_descriptors(crop)}

rm = pd.read_csv("/root/autodl-tmp/datasets/cbis-ddsm/processed/lesion-level/real-256-train-v1/manifest.csv")
real_rows = []
for _, r in rm.iterrows():
    if len(real_rows) >= 300: break
    try:
        real_rows.append({**feats(str(r["image_path"]), str(r["mask_path"])), "calc_type": str(r["calc_type"])})
    except Exception:
        pass
real = pd.DataFrame(real_rows)

bank = pd.read_csv("/root/autodl-tmp/experiments/ascr/ascr-real-reference-distribution-v3/manifest/manifest.csv")
syn_rows = []
for _, r in bank.iterrows():
    try:
        syn_rows.append({**feats(r["image_path"], r["support_mask_path"]), "calc_type": str(r["calc_type"])})
    except Exception:
        pass
syn = pd.DataFrame(syn_rows)

def primary(ct): return ct.split("-")[0] if ct else "UNKNOWN"
real["morph"] = real["calc_type"].map(primary)
syn["morph"] = syn["calc_type"].map(primary)

print("morph  group  n  laplacian  hf_energy  frangi_p95  components  area")
for m in ["PLEOMORPHIC","AMORPHOUS","FINE_LINEAR_BRANCHING","VASCULAR","PUNCTATE"]:
    for g, df in [("REAL", real), ("SYN", syn)]:
        sub = df[df["morph"] == m]
        if len(sub) == 0: continue
        print("%-22s %-4s %3d %9.4f %9.4f %10.4f %9.0f %5.0f" % (
            m, g, len(sub), sub["laplacian_var"].median(),
            sub["high_frequency_energy"].median(), sub["frangi_p95"].median(),
            sub["bright_component_count"].median(), sub["largest_bright_component_area"].median()))
