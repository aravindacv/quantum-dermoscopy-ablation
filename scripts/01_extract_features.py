"""Step 1 (GPU, needs images): frozen EfficientNet-B3 features for MILK10k and HAM10000.

Writes effb3_features.npz (keys {train,val,test}_idx_{F,P,Y,tone}) and ham_features.npz (F, y).

  python scripts/01_extract_features.py --milk-images DIR --milk-csv rarederm_merged_df.csv \
      --split rarederm_split_rebuilt.json --checkpoint best_efficientnet_b3.pt --ham DIR --out data
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from PIL import Image
from qda import CLASSES as CL

ap = argparse.ArgumentParser()
ap.add_argument("--milk-images", required=True, help="folder with <lesion_id>/<isic_id>.jpg")
ap.add_argument("--milk-csv", required=True, help="one row per image: lesion_id, isic_id, 11 class columns, skin_tone_class")
ap.add_argument("--split", required=True, help="JSON with train_idx, val_idx, test_idx (row numbers of --milk-csv)")
ap.add_argument("--checkpoint", required=True, help="fine-tuned EfficientNet-B3 state dict (key 'model')")
ap.add_argument("--ham", required=True, help="HAM10000 folder with HAM10000_metadata.csv and image folders")
ap.add_argument("--out", default="data")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv(a.milk_csv); sp = json.load(open(a.split))
net = torchvision.models.efficientnet_b3(weights=None); net.classifier[1] = nn.Linear(1536, 11)
sd = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model"]
net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}); net = net.eval().to(dev)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
rgb = lambda p: np.array(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR))


@torch.no_grad()
def encode(paths, with_probs):
    F, P = [], []
    for s in range(0, len(paths), 256):
        with ThreadPoolExecutor(8) as ex:
            X = np.stack(list(ex.map(rgb, paths[s:s + 256])))
        for b in range(0, len(X), 64):
            x = (torch.from_numpy(X[b:b + 64]).to(dev).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
            f = net.avgpool(net.features(x)).flatten(1); F.append(f.cpu().numpy())
            if with_probs: P.append(torch.sigmoid(net.classifier(f)).cpu().numpy())
    return np.concatenate(F), (np.concatenate(P) if with_probs else None)


t0, out = time.time(), {}
for part in ["train_idx", "val_idx", "test_idx"]:
    rows = df.iloc[np.array(sp[part])]
    F, P = encode([f"{a.milk_images}/{l}/{i}.jpg" for l, i in zip(rows.lesion_id, rows.isic_id)], True)
    out[part] = dict(F=F, P=P, Y=rows[CL].values.astype(np.float32), tone=rows.skin_tone_class.values)
    print(f"{part}: {F.shape} | {time.time() - t0:.0f}s")
np.savez_compressed(f"{a.out}/effb3_features.npz", **{f"{p}_{k}": v for p, d in out.items() for k, v in d.items()})

meta = pd.read_csv(f"{a.ham}/HAM10000_metadata.csv").drop_duplicates("lesion_id").reset_index(drop=True)
MAP = {"akiec": "AKIEC", "bcc": "BCC", "bkl": "BKL", "df": "DF", "mel": "MEL", "nv": "NV", "vasc": "VASC"}
paths = {f[:-4]: os.path.join(r, f) for r in [f"{a.ham}/HAM10000_images_part_1", f"{a.ham}/HAM10000_images_part_2"]
         for f in os.listdir(r)}
Fh, _ = encode([paths[i] for i in meta.image_id], False)
np.savez_compressed(f"{a.out}/ham_features.npz", F=Fh, y=meta.dx.map(MAP).map(CL.index).values)
print("HAM10000 lesions:", len(meta))
