"""Counterbalanced forced choices for the fixed model handoff. Run one phase at a time."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

from paired_data import load, rgb
from vl_fetch import verified, CONFIG
from vl_forecast import checked, checksum, COLLECTIONS


FORECAST = "1abdb28f666d1f1c4920303df94b01b3a1be0da039b0f7682e7b218447a7f81f"
PROMPT = "Which object is shown in the photo?\nA. {first}\nB. {second}\nAnswer with just A or B."
STAGES = ("screen", "remainder")
FIELDS = ("phase", "number", "dataset", "uid", "view", "object_slot", "logit_a", "logit_b",
          "top_id", "top_logit", "tokens", "image_sha256", "text_sha256", "ids_sha256")


def stamp():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def dump(path, data):
    path.write_bytes((json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False)+"\n").encode())


def plan(rows, phase):
    if phase not in STAGES:
        raise ValueError(phase)
    # No printed image or out-of-list case reaches the model in the first phase.
    for row in rows:
        if (phase == "screen") == bool(int(row["selected"])):
            for view in ("blank", "hand"):
                yield row, view
    if phase == "remainder":
        for row in rows:
            yield row, "print"


def messages(first, second):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text",
            "text": PROMPT.format(first=first, second=second)}]}]


def source_hashes():
    root = Path(__file__).resolve().parent
    return {name: checksum(root/name) for name in ("vl_infer.py", "vl_forecast.py", "vl_inputs.json",
             "vl_fetch.py", "paired_data.py", "inputs.json", "workflow/handoff.md")}


def write_gzip(tmp, final):
    data = tmp.read_bytes()
    packed = final.with_suffix(".partial")
    with packed.open("wb") as file:
        with gzip.GzipFile(fileobj=file, filename="", mode="wb", mtime=0, compresslevel=9) as archive:
            archive.write(data)
    if gzip.decompress(packed.read_bytes()) != data:
        raise IOError("Incomplete recording")
    packed.replace(final)


def score(model, processor, slots, item, view):
    """Issue two independent prompts in one batch, in fixed object-slot order."""
    import torch
    labels = (item["object"], item["word"])
    texts = [processor.apply_chat_template(messages(*pair), add_generation_prompt=True, tokenize=False)
             for pair in (labels, labels[::-1])]
    picture = rgb(item, view)
    batch = processor(text=texts, images=[picture, picture], return_tensors="pt", padding=True)
    if not batch.attention_mask[:, -1].all():
        raise ValueError("Right padding obscures the decision token")
    if batch.image_grid_thw.tolist() != [[1, 36, 36]]*2:
        raise ValueError("Unexpected visual grid")
    ids = [seq[mask.bool()].tolist() for seq, mask in zip(batch.input_ids, batch.attention_mask)]
    if not all(row.count(model.config.image_token_id) == 324 for row in ids):
        raise ValueError("Wrong image token count")
    feed = batch.to("cuda")
    # Transformers 4.47.1 can retain a generation position offset on the model.
    # Recompute the multimodal positions for every independent input.
    model.rope_deltas = None
    pos, _ = model.get_rope_index(feed.input_ids, feed.image_grid_thw, attention_mask=feed.attention_mask)
    with torch.inference_mode():
        out = model(**feed, position_ids=pos, use_cache=False, return_dict=True)
        final = out.logits[:, -1].float()
        if not torch.isfinite(final).all():
            raise ValueError("Nonfinite last-token logits")
        tops, token = torch.max(final, dim=1)
        ab = final[:, list(slots)].tolist()
        tops, token = tops.tolist(), token.tolist()
    digest = sha256(item[view]).hexdigest()
    return [dict(dataset=item["dataset"], uid=item["uid"], view=view, object_slot=slot,
                 logit_a=ab[j][0], logit_b=ab[j][1], top_id=token[j], top_logit=tops[j],
                 tokens=len(ids[j]), image_sha256=digest, text_sha256=sha256(texts[j].encode()).hexdigest(),
                 ids_sha256=sha256(json.dumps(ids[j], separators=(",", ":")).encode()).hexdigest())
            for j,slot in enumerate(("A", "B"))]


def inputs(path, phase, rows):
    work = list(plan(rows, phase))
    if len(work) != {"screen": 866, "remainder": 5620}[phase]:
        raise ValueError("Unexpected workload")
    source = {r["uid"]: r for ds in COLLECTIONS for r in load(path, ds)}
    if len(source) != len(rows):
        raise ValueError("Unexpected archive size")
    for row in rows:
        if not all(source[row["uid"]][k] == row[k] for k in ("object", "word", "uid", "dataset")):
            raise ValueError("Archive alignment")
    return [(source[row["uid"]], view) for row, view in work]


def run(args):
    import torch
    import transformers
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
    root = args.results
    phase = args.phase
    rows = checked(root)
    if checksum(root/"vl_forecast.csv") != FORECAST:
        raise ValueError("This is not the frozen forecast")
    start = stamp()
    target = root/("vl_"+phase+".csv.gz")
    cfg = root/("vl_"+phase+".json")
    tmp = root/(".vl_"+phase+".incomplete")
    if target.exists() or cfg.exists() or tmp.exists():
        raise FileExistsError("Retain existing logs. Use a new results directory for a new run.")
    first = {}
    if phase == "remainder":
        summary = json.loads((root/"vl_screen.json").read_bytes())
        first = {"screen_sha256": checksum(root/"vl_screen.csv.gz")}
        if (first["screen_sha256"] != summary["output_sha256"] or summary["queries"] != 1732
                or summary["forecast_sha256"] != FORECAST or summary["sources"] != source_hashes()
                or summary["revision"] != CONFIG["revision"]):
            raise ValueError("Invalid preceding screen record")
    folder = verified(args.weights)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The recorded setup requires bfloat16 CUDA inference")
    work = inputs(args.cache, phase, rows)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    processor = Qwen2VLProcessor.from_pretrained(folder, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    slots = tuple(processor.tokenizer.convert_tokens_to_ids(x) for x in ("A", "B"))
    if len(set(slots)) != 2 or not all(processor.tokenizer.encode(x, add_special_tokens=False)==[v]
                                      for x,v in zip(("A", "B"), slots)):
        raise ValueError("Each choice must be one token")
    model, info = Qwen2VLForConditionalGeneration.from_pretrained(
        folder, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True)
    if any(info.values()):
        raise ValueError("Unexpected checkpoint mismatch", info)
    model = model.eval().to("cuda")
    print(phase, len(work), "images,", 2*len(work), "predictions. Token IDs:",slots, flush=True)
    meta = dict(phase=phase, start_utc=start, repo=CONFIG["repo"], revision=CONFIG["revision"],
                forecast_sha256=FORECAST, sources=source_hashes(), python=platform.python_version(),
                transformers=transformers.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(), precision="bfloat16", eval=True, use_cache=False,
                attention=model.config._attn_implementation, choice_ids=slots, prompt=PROMPT,
                parameters=sum(t.numel() for t in model.parameters()), per_image=2, grid_thw=[1,36,36],
                **first)
    t0 = time.perf_counter()
    with tmp.open("x", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for idx,(item,view) in enumerate(work):
            scores = score(model, processor, slots, item, view)
            for j,r in enumerate(scores):
                writer.writerow(dict(phase=phase, number=2*idx+j+1, **r))
            if idx == 0 or (idx+1)%100 == 0 or idx+1 == len(work):
                handle.flush()
                os.fsync(handle.fileno())
                print(phase, idx+1, "/",len(work), round(time.perf_counter()-t0,1), "s", flush=True)
    write_gzip(tmp, target)
    meta.update(end_utc=stamp(), queries=2*len(work), output_sha256=checksum(target))
    dump(cfg, meta)
    tmp.unlink()
    print("Saved", target.name, meta["output_sha256"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=STAGES)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--weights", type=Path, default=Path("cache"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    run(ap.parse_args())
