"""Train two independent Casting models. The held-out test is never loaded here."""

import gc, time, random, shutil
from pathlib import Path
import numpy as np, torch
from torch import nn
from algorithms.common import ROOT, WEIGHTS, RUNS, write, revision, utc, sha
from algorithms.vision.casting import partition, load_data, network, norm, DEVICE, CFG


def train():
    torch.set_num_threads(4)
    out = RUNS / "D03"
    start = utc()
    git = revision()
    splits = partition()
    write(
        out / "partitions.jsonl",
        [dict(split=part, **row) for part, values in splits.items() for row in values],
    )
    fit, y = load_data(splits["train"])
    val, t = load_data(splits["validation"])
    stats = {
        part: {
            "OK": sum(r["label"] == 0 for r in values),
            "NG": sum(r["label"] == 1 for r in values),
        }
        for part, values in splits.items()
    }
    print(stats, flush=True)
    metrics = {}
    epochs = CFG["epochs"]
    batch = CFG["batch"]
    for k, (name, sz, init) in enumerate(zip(CFG["architectures"], CFG["sizes"], CFG["initial"])):
        source = ROOT / "models" / init
        if not source.is_file():
            source = Path(torch.hub.get_dir()) / "checkpoints" / init
        if not sha(source).startswith(init.split("-")[1].split(".")[0]):
            raise ValueError("pretrained hash mismatch")
        seed = CFG["seed"] + k
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        model = network(name, source)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-5)
        lossfun = nn.CrossEntropyLoss(weight=(len(y) / (2 * torch.bincount(y))).to(DEVICE))
        best = 1e20
        h = []
        dest = WEIGHTS / (name + "-casting.pt")
        scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == "cuda")
        for ep in range(epochs):
            st = time.time()
            model.train()
            losses = []
            for idx in torch.randperm(len(fit)).split(batch):
                x = norm(fit[idx], sz)
                label = y[idx].to(DEVICE)
                if random.random() < 0.5:
                    x = x.flip(3)
                if random.random() < 0.5:
                    x = x.flip(2)
                if k:
                    x = torch.rot90(x, random.randrange(4), (2, 3))
                    amp = torch.rand(len(x), 1, 1, 1, device=DEVICE)
                    x = (x * (0.87 + 0.26 * amp) + (torch.rand_like(amp) - 0.5) * 0.28).clamp(
                        -2.11, 2.24
                    )
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=DEVICE == "cuda"):
                    logits = model(x)
                    loss = lossfun(logits, label)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))
            scheduler.step()
            model.eval()
            with torch.no_grad():
                z = torch.cat([model(norm(b, sz)).cpu() for b in val.split(batch)])
            pred = z.argmax(1)
            vl = float(nn.functional.cross_entropy(z, t))
            accuracy = float((pred == t).float().mean())
            row = dict(
                epoch=ep + 1,
                loss=float(np.mean(losses)),
                validation_loss=vl,
                validation_accuracy=accuracy,
                validation_fn=int(((t == 1) & (pred == 0)).sum()),
                validation_fp=int(((t == 0) & (pred == 1)).sum()),
                seconds=round(time.time() - st, 2),
            )
            print(name, row, flush=True)
            h.append(row)
            write(out / (name + "-epochs.json"), h)
            if vl < best:
                best = vl
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "epoch": ep + 1,
                        "seed": seed,
                        "version": CFG["model_version"],
                    },
                    dest,
                )
                metrics[name] = dict(initial=sha(source), weight=sha(dest), selected=row)
        del optimizer, model, scaler, scheduler
        gc.collect()
        torch.cuda.empty_cache()
    write(
        out / "fit.json",
        dict(started=start, finished=utc(), git=git, config=CFG, splits=stats, models=metrics),
    )


if __name__ == "__main__":
    train()
