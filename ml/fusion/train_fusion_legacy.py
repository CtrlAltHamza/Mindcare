#!/usr/bin/env python
"""
train.py — Train the MindCare multimodal fusion network on EVERYTHING in the uploads folder.

  python train.py                       # scan ./uploads (or $MINDCARE_UPLOAD_DIR), extract features, train
  python train.py --dry-run             # only list assets + the labels that were found
  python train.py --epochs 80 --variants 4 --window-sec 5 --no-asr

What it does
  1. Ingests every image / video / audio file under the uploads folder (recursively, so a downloaded Urdu
     speech-emotion dataset can simply be copied in) and registers it in uploads/registry.json. Files are never
     renamed, moved or deleted — all derived features go to <out>/feature_cache.
  2. Builds multimodal samples with the SAME code the API uses (inference.build_multimodal_windows):
        vision (52-d)  : ensemble face detection, yaw/pitch/roll, geometry, expression probs, blur flags
        acoustic (89-d): F0 contour / MFCC / spectral-energy / rhythm  (Librosa)
        text (384-d)   : multilingual embedding of the Whisper (ur, transcribe) transcript
  3. ENSEMBLE AGGREGATION to resist camera/microphone overfitting: each asset is processed in N variants
     (variant 0 = original; others = random down/up-scaling, motion blur, brightness/contrast, mirror, audio
     gain + noise). Validation splits are by ASSET, never by variant/window, so there is no leakage.
  4. Trains a modality-masked multi-task network:
        reconstruction  (all samples, self-supervised, with modality dropout -> learns cross-modal imputation)
        emotion head    (only samples that have a label)
        distress head   (only samples that have a numeric distress label)
     Labels come from (a) registry labels (POST /api/uploads/label), (b) <uploads>/labels.csv
     [columns: filename|asset_id, emotion, distress], (c) emotion words that appear as a whole folder/file-name
     token (e.g. .../Angry/clip01.wav) unless --no-path-labels.
     HONESTY GATE: the emotion head is only exposed by the API when >= --min-labeled labelled samples covering
     >= 2 classes exist. Otherwise the checkpoint still provides cross-modal embeddings + a novelty score, and the
     API says so instead of inventing predictions.

Outputs: <out>/fusion_net.pt, fusion_meta.json, train_log.csv, train_report.json (+ timestamped copies).
Text-model note: the Keras dual-head text model is NOT retrained here (its dataset/notebook are separate).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import zlib
from datetime import datetime, timezone

import numpy as np

import inference as mc

EMOTION_ALIASES = {
    "normal": "normal", "neutral": "normal", "calm": "normal",
    "happy": "happy", "happiness": "happy", "joy": "happy",
    "sad": "sad", "sadness": "sad",
    "angry": "angry", "anger": "angry",
    "frustrated": "frustrated", "frustration": "frustrated", "disgust": "frustrated",
    "anxious": "anxious", "anxiety": "anxious", "fear": "anxious", "fearful": "anxious", "nervous": "anxious",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def emo_index(name):
    if name is None:
        return -1
    canon = EMOTION_ALIASES.get(str(name).strip().lower())
    return mc.FUSION_EMOTIONS.index(canon) if canon else -1


# ── labels ────────────────────────────────────────────────────────────────────
def load_label_table(root):
    table = {}
    p = os.path.join(root, "labels.csv")
    if not os.path.isfile(p):
        return table
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            key = row.get("asset_id") or row.get("filename") or row.get("file")
            if key:
                table[key] = row
                table[os.path.basename(key)] = row
    return table


def resolve_label(rec, table, use_path):
    """-> (emotion_idx or -1, distress or nan, source)"""
    emo, ds, src = -1, float("nan"), None
    lab = rec.get("labels") or {}
    if lab.get("emotion") is not None or lab.get("distress") is not None:
        emo, src = emo_index(lab.get("emotion")), "registry"
        if lab.get("distress") is not None:
            ds = float(lab["distress"])
    if emo < 0 and math.isnan(ds):
        for key in (rec["asset_id"], rec["stored_name"], rec["original_name"], os.path.basename(rec["relpath"])):
            row = table.get(key)
            if row:
                emo = emo_index(row.get("emotion"))
                try:
                    ds = float(row["distress"]) if row.get("distress") not in (None, "") else float("nan")
                except ValueError:
                    pass
                src = "labels.csv"
                break
    if emo < 0 and use_path:
        toks = set(re.split(r"[^a-z]+", rec["relpath"].lower()))
        found = {EMOTION_ALIASES[t] for t in toks if t in EMOTION_ALIASES}
        if len(found) == 1:
            emo, src = mc.FUSION_EMOTIONS.index(found.pop()), "path_token"
    return emo, ds, src


# ── augmentation ──────────────────────────────────────────────────────────────
def make_frame_augmenter(asset_seed, variant):
    if variant == 0:
        return None
    import cv2
    rng = np.random.RandomState((asset_seed + 7919 * variant) % (2 ** 31))
    scale, flip = rng.uniform(0.3, 0.85), rng.rand() < 0.5
    alpha, beta = rng.uniform(0.7, 1.3), rng.uniform(-25, 25)

    def aug(frame):
        h, w = frame.shape[:2]
        f = cv2.resize(frame, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)          # simulate a lower-resolution camera
        if rng.rand() < 0.35:                                               # motion blur
            L = int(rng.randint(5, 22))
            k = np.zeros((L, L), np.float32)
            k[L // 2, :] = 1.0
            M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
            k = cv2.warpAffine(k, M, (L, L))
            f = cv2.filter2D(f, -1, k / max(k.sum(), 1e-6))
        f = cv2.convertScaleAbs(f, alpha=alpha, beta=beta)
        return cv2.flip(f, 1) if flip else f
    return aug


def augment_wave(wave, asset_seed, variant):
    if variant == 0:
        return wave
    rng = np.random.RandomState((asset_seed + 104729 * variant) % (2 ** 31))
    y = wave * rng.uniform(0.6, 1.2)
    snr = rng.uniform(20, 35)
    p = float(np.mean(y ** 2)) + 1e-12
    y = y + rng.randn(len(y)).astype(np.float32) * math.sqrt(p / (10 ** (snr / 10)))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ── feature extraction per asset (cached) ─────────────────────────────────────
def cfg_hash(args, embedder_id):
    blob = json.dumps({"w": args.window_sec, "s": args.stride_sec, "fps": args.sample_fps, "emb": embedder_id,
                       "dims": mc.MODALITY_DIMS, "v": mc.FUSION_VERSION, "asr": not args.no_asr}, sort_keys=True)
    return hashlib.md5(blob.encode()).hexdigest()[:10]


def get_transcript(rec, wave, sr, cache_dir, use_asr):
    if wave is None or not use_asr:
        return []
    p = os.path.join(cache_dir, f"{rec['asset_id']}.asr.json")
    if os.path.isfile(p):
        return json.load(open(p, "r", encoding="utf-8")).get("segments", [])
    res = mc.get_asr().transcribe(wave, sr)
    if res.get("available"):
        json.dump({"asset_id": rec["asset_id"], "backend": res["backend"], "model": res.get("model"),
                   "text": res["text"], "segments": res["segments"]}, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        return res["segments"]
    print(f"    ASR unavailable for {rec['asset_id']}: {res.get('error')}", flush=True)
    return []


def extract_asset(rec, path, args, cache_dir, chash):
    """Returns list of cache files (one per variant). Loads wave/transcript once per asset."""
    aseed = zlib.crc32(rec["asset_id"].encode())
    kind = rec["kind"]
    files, wave, sr, segments, loaded = [], None, mc.TARGET_SR, None, False
    for variant in range(args.variants if kind != "image" or args.variants > 0 else 1):
        out = os.path.join(cache_dir, f"{rec['asset_id']}__v{variant}__{chash}.npz")
        if os.path.isfile(out):
            files.append(out)
            continue
        if not loaded and kind in ("audio", "video"):
            loaded = True
            try:
                wave, sr, _ = mc.load_audio_any(path)
            except Exception as exc:
                print(f"    no audio track for {rec['asset_id']} ({exc})", flush=True)
            segments = get_transcript(rec, wave, sr, cache_dir, not args.no_asr)
        w_aug = augment_wave(wave, aseed, variant) if wave is not None else None
        frame_aug = make_frame_augmenter(aseed, variant)
        if kind == "image":
            _res, recs = mc.get_vision().analyze_image(path, frame_transform=frame_aug)
            wins = [{"t0": 0.0, "t1": 0.0, "vision": mc.aggregate_vision_vector(recs[:1]) if recs else None,
                     "acoustic": None, "text_emb": None}]
        elif kind == "video":
            va = mc.get_vision().analyze_video(path, sample_fps=args.sample_fps, frame_transform=frame_aug, quiet=True)
            wins = mc.build_multimodal_windows(va["primary_records"], w_aug, sr, segments, va["duration"],
                                               args.window_sec, args.stride_sec, max_windows=args.max_windows)
        else:
            dur = len(wave) / sr if wave is not None else 0.0
            wins = mc.build_multimodal_windows(None, w_aug, sr, segments, dur, args.window_sec, args.stride_sec,
                                               max_windows=args.max_windows) if wave is not None else []
        K = len(wins)
        V, A, T, M = (np.zeros((K, mc.VISION_DIM), np.float32), np.zeros((K, mc.ACOUSTIC_DIM), np.float32),
                      np.zeros((K, mc.TEXT_EMB_DIM), np.float32), np.zeros((K, 3), np.float32))
        for i, w in enumerate(wins):
            for j, (key, arr) in enumerate((("vision", V), ("acoustic", A), ("text_emb", T))):
                if w.get(key) is not None:
                    arr[i], M[i, j] = w[key], 1.0
        np.savez_compressed(out, V=V, A=A, T=T, M=M, t0=np.array([w["t0"] for w in wins]), t1=np.array([w["t1"] for w in wins]))
        files.append(out)
    return files


# ── training ──────────────────────────────────────────────────────────────────
def train_network(data, args, out_dir, embedder_id):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    X = [data["V"], data["A"], data["T"]]
    M, Yem, Yds, G = data["M"], data["yem"], data["yds"], data["groups"]
    N = len(M)
    groups = sorted(set(G.tolist()))
    rng.shuffle(groups)
    n_val = int(math.ceil(args.val_frac * len(groups))) if len(groups) >= 5 else 0
    val_groups = set(groups[:n_val])
    va_idx = np.array([i for i in range(N) if G[i] in val_groups], dtype=np.int64)
    tr_idx = np.array([i for i in range(N) if G[i] not in val_groups], dtype=np.int64)
    print(f"  split by asset: train {len(tr_idx)} samples / {len(groups) - n_val} assets · "
          f"val {len(va_idx)} samples / {n_val} assets", flush=True)

    norm, Xn = {}, []
    for k, name in enumerate(mc.MODALITIES):
        present = tr_idx[M[tr_idx, k] > 0]
        if len(present) >= 2:
            mean, std = X[k][present].mean(0), X[k][present].std(0)
        else:
            mean, std = np.zeros(X[k].shape[1], np.float32), np.ones(X[k].shape[1], np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        norm[name] = {"mean": mean.astype(float).tolist(), "std": std.astype(float).tolist()}
        Xn.append(np.clip((X[k] - mean) / std, -10, 10) * M[:, k:k + 1])
    Xt = [torch.tensor(x, dtype=torch.float32, device=dev) for x in Xn]
    Mt = torch.tensor(M, dtype=torch.float32, device=dev)
    Yem_t = torch.tensor(Yem, dtype=torch.long, device=dev)
    Yds_t = torch.tensor(Yds, dtype=torch.float32, device=dev)

    lab_tr = tr_idx[Yem[tr_idx] >= 0]
    counts = np.bincount(Yem[lab_tr], minlength=len(mc.FUSION_EMOTIONS)) if len(lab_tr) else np.zeros(len(mc.FUSION_EMOTIONS))
    cw = torch.tensor(np.where(counts > 0, counts.sum() / (len(mc.FUSION_EMOTIONS) * np.maximum(counts, 1)), 0.0),
                      dtype=torch.float32, device=dev)

    net = mc.get_fusion_net_class()(hidden=args.hidden, dropout=args.dropout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    def run(idx, training):
        net.train(training)
        order = rng.permutation(idx) if training else idx
        tot = {"loss": 0.0, "rec": 0.0, "n": 0, "em_ok": 0, "em_n": 0}
        for s in range(0, len(order), args.batch):
            b = torch.tensor(order[s:s + args.batch], dtype=torch.long, device=dev)
            m, yem, yds = Mt[b], Yem_t[b], Yds_t[b]
            m_in = m.clone()
            if training:
                drop = (torch.rand_like(m) < args.modality_dropout) & (m > 0)
                m_in[drop] = 0
                dead = m_in.sum(1) == 0
                m_in[dead] = m[dead]
            with torch.set_grad_enabled(training):
                out = net(Xt[0][b] * m_in[:, 0:1], Xt[1][b] * m_in[:, 1:2], Xt[2][b] * m_in[:, 2:3], m_in)
                rec_sum, den = 0.0, 0.0
                for k in range(3):
                    err = ((out["recon"][k] - Xt[k][b]) ** 2).mean(1)
                    rec_sum = rec_sum + (err * m[:, k]).sum()
                    den = den + m[:, k].sum()
                rec = rec_sum / torch.clamp(torch.as_tensor(den), min=1.0)
                loss = rec
                lab = yem >= 0
                if lab.any():
                    loss = loss + args.w_emotion * F.cross_entropy(out["emotion_logits"][lab], yem[lab], weight=cw)
                    tot["em_ok"] += int((out["emotion_logits"][lab].argmax(1) == yem[lab]).sum())
                    tot["em_n"] += int(lab.sum())
                dl = ~torch.isnan(yds)
                if dl.any():
                    loss = loss + args.w_distress * F.binary_cross_entropy_with_logits(out["distress_logit"][dl], yds[dl])
                if training:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            tot["loss"] += float(loss) * len(b)
            tot["rec"] += float(rec) * len(b)
            tot["n"] += len(b)
        n = max(tot["n"], 1)
        return {"loss": tot["loss"] / n, "rec": tot["rec"] / n, "acc": (tot["em_ok"] / tot["em_n"]) if tot["em_n"] else None}

    best, best_state, bad, log = float("inf"), None, 0, []
    for ep in range(1, args.epochs + 1):
        tr = run(tr_idx, True)
        va = run(va_idx, False) if len(va_idx) else None
        sched.step()
        crit = (va or tr)["loss"]
        log.append({"epoch": ep, "train_loss": tr["loss"], "train_rec": tr["rec"], "train_acc": tr["acc"],
                    "val_loss": va["loss"] if va else None, "val_acc": va["acc"] if va else None})
        if crit < best - 1e-5:
            best, bad = crit, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"  epoch {ep:03d} | train {tr['loss']:.4f} (rec {tr['rec']:.4f}) | "
                  f"val {('%.4f' % va['loss']) if va else '-'} | val_acc {('%.3f' % va['acc']) if va and va['acc'] is not None else '-'}", flush=True)
        if len(va_idx) and bad >= args.patience:
            print(f"  early stop at epoch {ep}", flush=True)
            break
    net.load_state_dict(best_state)
    net.eval()

    errs = []
    with torch.no_grad():
        for s in range(0, N, 256):
            sl = slice(s, s + 256)
            out = net(Xt[0][sl] * Mt[sl, 0:1], Xt[1][sl] * Mt[sl, 1:2], Xt[2][sl] * Mt[sl, 2:3], Mt[sl])
            e = torch.stack([((out["recon"][k] - Xt[k][sl]) ** 2).mean(1) for k in range(3)], 1)
            errs.append(((e * Mt[sl]).sum(1) / torch.clamp(Mt[sl].sum(1), min=1.0)).cpu().numpy())
    errs = np.concatenate(errs)

    n_lab_em = int((Yem >= 0).sum())
    n_cls = int(len(set(Yem[Yem >= 0].tolist())))
    n_lab_ds = int((~np.isnan(Yds)).sum())
    supervised = n_lab_em >= args.min_labeled and n_cls >= 2
    metrics = {"best_criterion_loss": best, "val_emotion_acc": next((l["val_acc"] for l in reversed(log) if l["val_acc"] is not None), None),
               "epochs_run": len(log)}
    meta = {"version": mc.FUSION_VERSION, "created_utc": utc(), "hidden": args.hidden, "dims": mc.MODALITY_DIMS,
            "emotions": mc.FUSION_EMOTIONS, "norm": norm, "text_embedder": embedder_id,
            "recon_mean": float(errs.mean()), "recon_std": float(max(errs.std(), 1e-6)),
            "num_samples": int(N), "num_assets": len(groups), "num_labeled_emotion": n_lab_em, "num_labeled_distress": n_lab_ds,
            "num_classes_labeled": n_cls, "supervised_trained": bool(supervised),
            "distress_trained": bool(supervised and n_lab_ds >= args.min_labeled), "metrics": metrics,
            "modality_coverage": {m: int((M[:, k] > 0).sum()) for k, m in enumerate(mc.MODALITIES)},
            "args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))}}
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tmp = os.path.join(out_dir, "fusion_net.pt.tmp")
    torch.save(best_state, tmp)
    torch.save(best_state, os.path.join(out_dir, f"fusion_net_{stamp}.pt"))      # timestamped history (never overwritten)
    os.replace(tmp, os.path.join(out_dir, "fusion_net.pt"))
    for name in ("fusion_meta.json", f"fusion_meta_{stamp}.json"):
        json.dump(meta, open(os.path.join(out_dir, name), "w", encoding="utf-8"), indent=2)
    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    return meta


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Train the MindCare multimodal fusion network from the uploads folder.")
    ap.add_argument("--uploads", default=mc.UPLOAD_DIR)
    ap.add_argument("--out", default=mc.FUSION_DIR)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--modality-dropout", type=float, default=0.25)
    ap.add_argument("--w-emotion", type=float, default=1.0)
    ap.add_argument("--w-distress", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--variants", type=int, default=3, help="augmented views per asset (1 = original only)")
    ap.add_argument("--window-sec", type=float, default=5.0)
    ap.add_argument("--stride-sec", type=float, default=2.5)
    ap.add_argument("--max-windows", type=int, default=120)
    ap.add_argument("--sample-fps", type=float, default=mc.VIDEO_SAMPLE_FPS)
    ap.add_argument("--min-labeled", type=int, default=30)
    ap.add_argument("--no-asr", action="store_true", help="skip Whisper (no text modality)")
    ap.add_argument("--no-path-labels", action="store_true")
    ap.add_argument("--max-assets", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.variants = max(1, args.variants)

    os.environ["MINDCARE_UPLOAD_DIR"] = args.uploads
    mc.banner("TRAINING: SCANNING UPLOADS DIRECTORY", uploads_dir=os.path.abspath(args.uploads))
    reg = mc.UploadRegistry(args.uploads) if os.path.abspath(args.uploads) != mc.UPLOAD_DIR else mc.get_registry()
    reg.scan()
    assets = [r for r in reg.list() if r["kind"] in ("image", "video", "audio")]
    if args.max_assets:
        assets = assets[:args.max_assets]
    table = load_label_table(args.uploads)
    labels = {a["asset_id"]: resolve_label(a, table, not args.no_path_labels) for a in assets}
    by_kind = {k: sum(1 for a in assets if a["kind"] == k) for k in ("image", "video", "audio")}
    n_lab = sum(1 for v in labels.values() if v[0] >= 0)
    mc.banner("TRAINING DATA INVENTORY", assets=len(assets), **by_kind, with_emotion_label=n_lab,
              label_sources=sorted({v[2] for v in labels.values() if v[2]}) or "none")
    if not assets:
        print("No media found. Put images/videos/audio into the uploads folder (or upload via the API) and re-run.")
        return 1
    if args.dry_run:
        for a in assets:
            e, d, s = labels[a["asset_id"]]
            print(f"  {a['asset_id']:<12} {a['kind']:<6} {a['relpath']:<60} label={mc.FUSION_EMOTIONS[e] if e >= 0 else '-'} ({s or '-'})")
        return 0
    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is required for training: pip install torch")
        return 2

    out_cache = os.path.join(args.out, "feature_cache")
    os.makedirs(out_cache, exist_ok=True)
    embedder_id = mc.get_embedder().current_id()
    chash = cfg_hash(args, embedder_id)
    print(f"  text embedder: {embedder_id} · cache key {chash}", flush=True)
    parts = {"V": [], "A": [], "T": [], "M": [], "yem": [], "yds": [], "groups": []}
    t0 = time.time()
    for n, rec in enumerate(assets, 1):
        path = reg.abs_path(rec)
        print(f"[{n}/{len(assets)}] {rec['kind']:<5} {rec['relpath']}", flush=True)
        try:
            files = extract_asset(rec, path, args, out_cache, chash)
        except Exception as exc:                                         # one bad file must not stop the run
            print(f"    SKIPPED ({type(exc).__name__}: {exc})", flush=True)
            reg.update(rec["asset_id"], status="train_skipped", train_error=str(exc))
            continue
        e, d, _src = labels[rec["asset_id"]]
        for fpath in files:
            z = np.load(fpath)
            keep = z["M"].sum(1) > 0
            k = int(keep.sum())
            if not k:
                continue
            for key in ("V", "A", "T", "M"):
                parts[key].append(z[key][keep])
            parts["yem"].append(np.full(k, e, np.int64))
            parts["yds"].append(np.full(k, d, np.float32))
            parts["groups"].append(np.array([rec["asset_id"]] * k))
        reg.update(rec["asset_id"], status="trained_on" if files else rec.get("status"))
    if not parts["M"]:
        print("No usable samples were produced (no faces detected / audio too short?). See messages above.")
        return 1
    data = {k: np.concatenate(v) for k, v in parts.items()}
    cov = {m: int((data["M"][:, i] > 0).sum()) for i, m in enumerate(mc.MODALITIES)}
    mc.banner("TRAINING FUSION NETWORK", samples=len(data["M"]), assets=len(set(data["groups"].tolist())),
              modality_coverage=cov, labelled_samples=int((data["yem"] >= 0).sum()),
              feature_extraction_min=round((time.time() - t0) / 60, 1))
    meta = train_network(data, args, args.out, embedder_id)
    json.dump({"meta": meta, "inventory": by_kind}, open(os.path.join(args.out, "train_report.json"), "w"), indent=2)
    mc.banner("TRAINING COMPLETE", checkpoint=os.path.join(os.path.abspath(args.out), "fusion_net.pt"),
              supervised_heads_exposed=meta["supervised_trained"], labelled=meta["num_labeled_emotion"],
              val_emotion_acc=meta["metrics"]["val_emotion_acc"], novelty_baseline=round(meta["recon_mean"], 4))
    if not meta["supervised_trained"]:
        print(f"NOTE: only {meta['num_labeled_emotion']} labelled samples in {meta['num_classes_labeled']} class(es) "
              f"(need >= {args.min_labeled} in >= 2). The API will report novelty/embeddings only, not emotion. "
              f"Label assets via POST /api/uploads/label or uploads/labels.csv and re-run.")
    print("Restart the Flask server (or POST nothing — the runtime loads the checkpoint on first use) to pick it up.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
