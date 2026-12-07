"""Distillation pilot: a frozen teacher labels tokens, our student learns.

The teacher is a pretrained causal LM loaded through transformers. The
student is our own TinyCausalLM with a delta trunk, soft exact slots and
tied embeddings, trained on Don Quijote tokens with cross-entropy plus a
top-k KL term against the teacher logits. Checkpoints are written so a
Colab session can resume after a disconnect.
"""

import argparse
import json
import math
import os
import time
import urllib.request

import torch
import torch.nn.functional as F

from tiny_lm import TinyCausalLM, lr_at_step

TEACHER_NAME = "Qwen/Qwen2.5-3B-Instruct"
TEXT_URL = "https://www.gutenberg.org/cache/epub/2000/pg2000.txt"


def topk_distillation_loss(student_logits, teacher_logits, temperature=2.0, topk=50):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    k = min(topk, teacher_logits.size(-1))
    teacher_values, indices = torch.topk(teacher_logits, k=k, dim=-1)
    teacher_probs = torch.softmax(teacher_values / temperature, dim=-1)
    student_values = torch.gather(
        student_logits / temperature, dim=-1, index=indices
    )
    student_log_probs = torch.log_softmax(student_values, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(-1).mean()
    return kl * temperature * temperature


def save_checkpoint_atomic(path, payload):
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def build_student(
    vocab_size, d_model=128, n_layer=4, exact_slots=16, trunk_type="delta_int8"
):
    model = TinyCausalLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layer=n_layer,
        n_head=4,
        max_len=4096,
        trunk_type=trunk_type,
        exact_slots=exact_slots,
        soft_slots=True,
        slot_temperature=0.1,
        slot_blend=0.5,
        delta_chunk_size=64,
        slot_quantization="int8",
        expanded_dim=67,
    )
    with torch.no_grad():
        model.token_embedding.weight.normal_(0.0, 0.02)
        model.position_embedding.weight.normal_(0.0, 0.02)
    model.lm_head.weight = model.token_embedding.weight
    return model


def download_text(url=TEXT_URL):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read().decode("utf-8", errors="ignore")


def evaluate(model, windows, device):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for inputs, targets in windows:
            logits = model(inputs.to(device))
            total += float(
                F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1).to(device),
                ).item()
            )
            count += 1
    model.train()
    return total / max(1, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--exact-slots", type=int, default=16)
    parser.add_argument(
        "--trunk", choices=["delta_int8", "transformer"], default="delta_int8"
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--checkpoint", default="/content/distill_checkpoint.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--teacher", default=TEACHER_NAME)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        json.dumps(
            {
                "event": "start",
                "device": str(device),
                "teacher": args.teacher,
                "steps": args.steps,
            }
        ),
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.float16
    ).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    text = download_text()
    token_ids = tokenizer(text, return_tensors="pt")["input_ids"][0]
    eval_count = max(8192, len(token_ids) // 50)
    train_ids = token_ids[:-eval_count]
    eval_ids = token_ids[-eval_count:]
    print(
        json.dumps(
            {
                "event": "data",
                "train_tokens": int(len(train_ids)),
                "eval_tokens": int(len(eval_ids)),
                "vocab": len(tokenizer),
            }
        ),
        flush=True,
    )

    student = build_student(
        vocab_size=len(tokenizer),
        d_model=args.d_model,
        n_layer=args.n_layer,
        exact_slots=args.exact_slots,
        trunk_type=args.trunk,
    ).to(device)
    print(
        json.dumps(
            {
                "event": "student",
                "trunk": args.trunk,
                "parameters": sum(p.numel() for p in student.parameters()),
            }
        ),
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=0.01
    )
    warmup = max(1, args.steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda current: lr_at_step(current, args.steps, 1.0, warmup),
    )

    start_step = 0
    if args.resume and os.path.exists(args.checkpoint):
        saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
        student.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if "scheduler" in saved:
            scheduler.load_state_dict(saved["scheduler"])
        start_step = int(saved["step"])
        print(
            json.dumps({"event": "resumed", "step": start_step}), flush=True
        )

    def make_windows(source, count):
        windows = []
        stride = max(1, (len(source) - args.seq_len) // count)
        for index in range(count):
            start = index * stride
            chunk = source[start : start + args.seq_len + 1]
            windows.append((chunk[:-1].unsqueeze(0), chunk[1:].unsqueeze(0)))
        return windows

    eval_windows = make_windows(eval_ids, 8)
    started = time.perf_counter()
    student.train()
    for step in range(start_step, args.steps):
        offsets = torch.randint(
            0,
            len(train_ids) - args.seq_len - 1,
            (args.batch_size,),
            device=device,
        )
        windows = torch.stack(
            [
                train_ids[offset : offset + args.seq_len + 1].to(device)
                for offset in offsets.tolist()
            ]
        )
        inputs = windows[:, :-1]
        targets = windows[:, 1:]
        with torch.no_grad():
            teacher_logits = teacher(inputs).logits.float()
        student_logits = student(inputs)
        ce = F.cross_entropy(
            student_logits.reshape(-1, student_logits.size(-1)),
            targets.reshape(-1),
        )
        kl = topk_distillation_loss(
            student_logits,
            teacher_logits,
            temperature=args.temperature,
            topk=args.topk,
        )
        loss = ce + kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if (step + 1) % 20 == 0 or step == start_step:
            print(
                json.dumps(
                    {
                        "event": "train",
                        "step": step + 1,
                        "loss": float(loss.item()),
                        "ce": float(ce.item()),
                        "kl": float(kl.item()),
                    }
                ),
                flush=True,
            )
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            bits = evaluate(student, eval_windows, device) / math.log(2)
            print(
                json.dumps(
                    {
                        "event": "eval",
                        "step": step + 1,
                        "bits_per_token": bits,
                        "seconds": round(time.perf_counter() - started, 1),
                    }
                ),
                flush=True,
            )
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            save_checkpoint_atomic(
                args.checkpoint,
                {
                    "step": step + 1,
                    "model": student.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
            )
            print(
                json.dumps(
                    {"event": "checkpoint", "step": step + 1, "path": args.checkpoint}
                ),
                flush=True,
            )
    print(json.dumps({"event": "done", "seconds": round(time.perf_counter() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
