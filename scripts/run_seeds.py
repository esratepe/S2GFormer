"""S2GFormer'ı birden çok veri seti ve seed için çalıştırır, sonuçları Drive'a ve W&B'ye kaydeder.

Bu betik orijinal koda dokunmaz: her koşu için `python Main ...` komutunu ayrı bir süreç
olarak başlatır, çıktısını satır satır okur ve şunları kaydeder:

    <out_root>/<veri seti>/seed03_<commit>/
        config.json    komut, parametreler, commit, GPU, süre
        metrics.json   OA, AA, Kappa, sınıf bazında doğruluk
        history.csv    epoch bazında eğitim kaybı ve doğruluğu
        run.log        Main'in tam çıktısı

Bittiğinde <out_root>/summary.csv ve summary.md dosyalarına veri seti bazında
ortalama ± std yazar ve makaledeki değerlerle karşılaştırır.

Kesinti olursa aynı komutu yeniden çalıştırmak yeterli: metrics.json'u olan koşular atlanır.

Örnek:
    python -u scripts/run_seeds.py --out_root /content/drive/MyDrive/hsi-gnn-PHD/results/S2GFormer_orig \
        --datasets Indian Salinas Houston --seeds 0-9 --wandb_project hsi-s2gformer
"""
import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Koddaki yorumdan: "ip70 sa 70 hu 100". Diğer ayarlar (patch 9, lr 5e-4, 200 epoch) Main'in varsayılanları.
PCA_BY_DATASET = {"Indian": 70, "Salinas": 70, "Houston": 100, "PaviaU": 70}

# Makale, Tablo III-V (S2GFormer satırı): OA, AA, Kappa (ortalama, std)
PAPER = {
    "Indian": {"OA": (93.55, 0.47), "AA": (96.56, 0.35), "Kappa": (92.62, 0.53)},
    "Salinas": {"OA": (96.92, 0.36), "AA": (98.23, 0.07), "Kappa": (95.62, 0.31)},
    "Houston": {"OA": (94.12, 0.82), "AA": (95.07, 0.55), "Kappa": (94.66, 0.56)},
}

DATA_FILES = {
    "Indian": ["Indian_pines_corrected.mat", "Indian_pines_gt.mat"],
    "Salinas": ["Salinas_corrected.mat", "Salinas_gt.mat"],
    "Houston": ["Houston.mat", "Houston_gt.mat"],
    "PaviaU": ["PaviaU.mat", "PaviaU_gt.mat"],
}

EPOCH_RE = re.compile(r"Epoch:\s*(\d+)\s+train_loss:\s*([\d.eE+-]+)\s+train_acc:\s*([\d.eE+-]+)")
OA_RE = re.compile(r"^OA\s*:\s*([\d.]+)%")
AA_RE = re.compile(r"^AA\s*:\s*([\d.]+)%")
KAPPA_RE = re.compile(r"^Kappa\s*:\s*(-?[\d.]+)")


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
        return out.splitlines()[0] if out else "yok"
    except FileNotFoundError:
        return "yok"


def wandb_ready():
    """W&B kurulu ve giriş yapılmışsa modülü döndürür, değilse None."""
    try:
        import wandb
        if os.environ.get("WANDB_API_KEY") or wandb.api.api_key:
            return wandb
    except Exception:
        pass
    return None


def run_one(args, ds, seed, commit, wandb):
    run_dir = os.path.join(args.out_root, ds, f"seed{seed:02d}_{commit}")
    if os.path.exists(os.path.join(run_dir, "metrics.json")):
        print(f"[atla] {ds} seed {seed}: zaten var ({run_dir})")
        return json.load(open(os.path.join(run_dir, "metrics.json")))
    os.makedirs(run_dir, exist_ok=True)

    pca = args.pca if args.pca else PCA_BY_DATASET.get(ds, 70)
    cmd = [sys.executable, "-u", args.main, "--dataset", ds, "--seed", str(seed), "--num_run", "1",
           "--epoches", str(args.epoches), "--PCA_band", str(pca)] + args.extra
    config = {
        "model": "S2GFormer (yayımlanan kod)", "dataset": ds, "seed": seed, "commit": commit,
        "epoches": args.epoches, "PCA_band": pca, "num_run": 1, "extra_args": args.extra,
        "command": " ".join(cmd), "gpu": gpu_name(), "started": datetime.now().isoformat(timespec="seconds"),
        "protocol": "Main varsayılanları (patch 9, lr 5e-4, depth 5, heads 4, batch 64); "
                    "sınıf başına 30 eğitim pikseli; seed bölmeyi belirler; "
                    "test OA'sı son %5 epoch'ta 10'un katlarında ve son epoch'ta ölçülür, en iyisi raporlanır (orijinal, sızıntılı)",
    }
    json.dump(config, open(os.path.join(run_dir, "config.json"), "w"), indent=2, ensure_ascii=False)

    wrun = None
    if wandb is not None:
        wrun = wandb.init(project=args.wandb_project, group=ds, name=f"{ds}_seed{seed:02d}_{commit}",
                          config=config, reinit=True, dir="/tmp")

    history, class_acc, final = [], [], {}
    in_class_block = False
    t0 = time.time()
    with open(os.path.join(run_dir, "run.log"), "w") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            s = line.strip()
            m = EPOCH_RE.search(s)
            if m:
                ep, loss, acc = int(m.group(1)), float(m.group(2)), float(m.group(3))
                history.append((ep, loss, acc))
                if wrun is not None:
                    wrun.log({"epoch": ep, "train_loss": loss, "train_acc": acc})
                if ep % 50 == 0 or ep == args.epoches:
                    print(f"  {ds} seed {seed}: epoch {ep}/{args.epoches}  loss {loss:.4f}  acc {acc:.2f}", flush=True)
                continue
            if s.startswith("class acc"):
                in_class_block, class_acc = True, []
                continue
            if in_class_block:
                if s == "---":
                    in_class_block = False if class_acc else True
                    continue
                try:
                    class_acc.append(float(s))
                except ValueError:
                    pass
                continue
            for key, rx in (("OA", OA_RE), ("AA", AA_RE), ("Kappa", KAPPA_RE)):
                mm = rx.match(s)
                if mm:
                    final[key] = float(mm.group(1))
        proc.wait()
    elapsed = time.time() - t0

    with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc"])
        w.writerows(history)

    if proc.returncode != 0 or not {"OA", "AA", "Kappa"} <= final.keys():
        if wrun is not None:
            wrun.finish(exit_code=1)
        print(f"[HATA] {ds} seed {seed}: çıkış kodu {proc.returncode}. Son satırlar ({run_dir}/run.log):")
        print("".join(open(os.path.join(run_dir, "run.log")).readlines()[-15:]))
        return None

    metrics = {**final, "class_acc": class_acc, "seconds": round(elapsed, 1),
               "final_train_loss": history[-1][1] if history else None}
    json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)
    if wrun is not None:
        wrun.summary.update({"OA": final["OA"], "AA": final["AA"], "Kappa": final["Kappa"], "seconds": elapsed})
        wrun.log({"class_acc": wandb.Table(columns=["class", "acc"],
                                            data=[[i + 1, a] for i, a in enumerate(class_acc)])})
        wrun.finish()
    print(f"[tamam] {ds} seed {seed}: OA {final['OA']:.2f}  AA {final['AA']:.2f}  "
          f"Kappa {final['Kappa']:.2f}  ({elapsed / 60:.1f} dk)", flush=True)
    return metrics


def summarize(out_root, commit):
    rows, lines = [], ["| Veri | n | OA | AA | Kappa | Makale OA | Fark (OA) |", "|---|---|---|---|---|---|---|"]
    for ds in sorted(os.listdir(out_root)):
        d = os.path.join(out_root, ds)
        if not os.path.isdir(d):
            continue
        ms = []
        for sub in sorted(os.listdir(d)):
            p = os.path.join(d, sub, "metrics.json")
            if sub.endswith(commit) and os.path.exists(p):
                m = json.load(open(p))
                ms.append(m)
                rows.append({"dataset": ds, "run": sub, "OA": m["OA"], "AA": m["AA"], "Kappa": m["Kappa"],
                             "seconds": m.get("seconds")})
        if not ms:
            continue

        def ms_(k):
            v = [m[k] for m in ms]
            return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

        oa, aa, ka = ms_("OA"), ms_("AA"), ms_("Kappa")
        p = PAPER.get(ds)
        paper_oa = f"{p['OA'][0]:.2f} ± {p['OA'][1]:.2f}" if p else "-"
        diff = f"{oa[0] - p['OA'][0]:+.2f}" if p else "-"
        lines.append(f"| {ds} | {len(ms)} | {oa[0]:.2f} ± {oa[1]:.2f} | {aa[0]:.2f} ± {aa[1]:.2f} | "
                     f"{ka[0]:.2f} ± {ka[1]:.2f} | {paper_oa} | {diff} |")
    with open(os.path.join(out_root, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "run", "OA", "AA", "Kappa", "seconds"])
        w.writeheader()
        w.writerows(rows)
    text = f"Commit {commit} — std: örneklem std (n−1)\n\n" + "\n".join(lines) + "\n"
    open(os.path.join(out_root, "summary.md"), "w").write(text)
    print("\n" + text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["Indian", "Salinas", "Houston"])
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--epoches", type=int, default=200)
    ap.add_argument("--pca", type=int, default=0, help="0: veri setine göre (IP/SA 70, Houston 100)")
    ap.add_argument("--wandb_project", default="hsi-s2gformer")
    ap.add_argument("--main", default="Main", help="çalıştırılacak betik (test için değiştirilebilir)")
    ap.add_argument("--allow_dirty", action="store_true", help="commit'lenmemiş değişikliğe izin ver (önerilmez)")
    args, extra = ap.parse_known_args()
    args.extra = extra

    commit = git("rev-parse", "--short", "HEAD") or "nogit"
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty and not args.allow_dirty:
        sys.exit(f"Commit'lenmemiş değişiklik var, sonuçların hangi koddan geldiği belirsiz olur:\n{dirty}")

    missing = [f for ds in args.datasets for f in DATA_FILES.get(ds, [])
               if not os.path.exists(os.path.join(REPO, "data", f))]
    if missing:
        sys.exit("data/ klasöründe eksik dosya: " + ", ".join(missing))

    wandb = wandb_ready()
    print(f"Commit {commit} | GPU: {gpu_name()} | W&B: {'açık → ' + args.wandb_project if wandb else 'kapalı'}")
    seeds = parse_seeds(args.seeds)
    for ds in args.datasets:
        for s in seeds:
            run_one(args, ds, s, commit, wandb)
    summarize(args.out_root, commit)


if __name__ == "__main__":
    main()
