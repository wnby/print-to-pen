"""Run the second decoder on exactly the same fixed list and complement."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

from paired_data import rgb
from smol_fetch import verified, CONFIG
from vl_forecast import checked, checksum
from vl_infer import (FIELDS, FORECAST, PROMPT, STAGES, dump, inputs, messages,
                      source_hashes as shared_hashes, stamp, write_gzip)


SMOL_FIELDS = FIELDS + ("bare_a","bare_b")


def source_hashes():
    base = Path(__file__).resolve().parent
    files = ("smol_infer.py", "smol_fetch.py", "smol_inputs.json", "workflow/smol.md")
    return {**shared_hashes(), **{name: checksum(base/name) for name in files}}


def components(folder):
    from transformers import Idefics3Processor
    processor = Idefics3Processor.from_pretrained(folder, local_files_only=True,
                                                size={"longest_edge":768})
    processor.tokenizer.padding_side = "left"
    if (processor.image_processor.size != {"longest_edge":768} or processor.image_seq_len != 81
            or processor.tokenizer.convert_tokens_to_ids("<image>") != 49153):
        raise ValueError("Unexpected processor revision")
    slots = (330,389,49,50)
    encode = lambda s: processor.tokenizer.encode(s, add_special_tokens=False)
    for s,i in zip((" A"," B","A","B"),slots):
        if encode(s) != [i] or encode("Assistant:"+s) != encode("Assistant:")+[i]:
            raise ValueError("Unexpected answer-token boundary")
    return processor, slots


def score(model, processor, slots, item, view):
    """Hold the image fixed and present the two answer orders in a batch."""
    import torch
    labels = (item["object"], item["word"])
    texts = [processor.apply_chat_template(messages(*pair), add_generation_prompt=True, tokenize=False)
             for pair in (labels, labels[::-1])]
    if not all(t.endswith("Assistant:") and t.count("<image>")==1 for t in texts):
        raise ValueError("Unexpected chat template")
    raw = list(texts)
    picture = rgb(item, view)
    batch = processor(text=texts, images=[picture, picture], return_tensors="pt", padding=True)
    if tuple(batch.pixel_values.shape)!=(2,5,3,384,384) or not batch.pixel_attention_mask.all():
        raise ValueError("Expected four local tiles and one overview without pixel padding")
    if not batch.attention_mask[:,-1].all() or not (batch.input_ids[:,-1]==42).all():
        raise ValueError("Decision must follow the assistant prefix")
    ids = [seq[mask.bool()].tolist() for seq, mask in zip(batch.input_ids, batch.attention_mask)]
    if not all(row.count(model.config.image_token_id)==405 for row in ids):
        raise ValueError("Unexpected visual token count")
    with torch.inference_mode():
        out = model(**batch.to("cuda"), use_cache=False, return_dict=True)
        final = out.logits[:, -1].float()
        if not torch.isfinite(final).all():
            raise ValueError("Nonfinite last-token logits")
        tops,token = torch.max(final,dim=1)
        ab = final[:,list(slots)].tolist()
        tops,token = tops.tolist(),token.tolist()
    fp = sha256(item[view]).hexdigest()
    return [dict(dataset=item["dataset"], uid=item["uid"], view=view, object_slot=slot,
                 logit_a=ab[j][0], logit_b=ab[j][1], bare_a=ab[j][2], bare_b=ab[j][3],
                 top_id=token[j], top_logit=tops[j], tokens=len(ids[j]), image_sha256=fp,
                 text_sha256=sha256(raw[j].encode()).hexdigest(),
                 ids_sha256=sha256(json.dumps(ids[j], separators=(",", ":")).encode()).hexdigest())
            for j,slot in enumerate(("A","B"))]


def run(args):
    import torch
    import transformers
    from transformers import Idefics3ForConditionalGeneration
    root = args.results
    phase = args.phase
    rows = checked(root)
    if checksum(root/"vl_forecast.csv") != FORECAST:
        raise ValueError("This is not the frozen forecast")
    start = stamp()
    target = root/("smol_"+phase+".csv.gz")
    cfg = root/("smol_"+phase+".json")
    tmp = root/(".smol_"+phase+".incomplete")
    if target.exists() or cfg.exists() or tmp.exists():
        raise FileExistsError("Retain existing logs. Use a new results directory for a new run.")
    first = {}
    if phase == "remainder":
        summary = json.loads((root/"smol_screen.json").read_bytes())
        first = {"screen_sha256": checksum(root/"smol_screen.csv.gz")}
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
    processor,slots = components(folder)
    model, info = Idefics3ForConditionalGeneration.from_pretrained(
        folder, local_files_only=True, torch_dtype=torch.bfloat16, output_loading_info=True)
    if any(info.values()):
        raise ValueError("Unexpected checkpoint mismatch", info)
    model = model.eval().to("cuda")
    print(phase, len(work), "images,", 2*len(work), "predictions. Token IDs:",slots, flush=True)
    meta = dict(phase=phase, start_utc=start, repo=CONFIG["repo"], revision=CONFIG["revision"],
                forecast_sha256=FORECAST, sources=source_hashes(), python=platform.python_version(),
                transformers=transformers.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(), precision="bfloat16", eval=True, use_cache=False,
                attention=model.config._attn_implementation, choice_ids=slots[:2], bare_ids=slots[2:], prompt=PROMPT,
                parameters=sum(t.numel() for t in model.parameters()), per_image=2,
                tiles=5, tile_size=384, image_tokens=405, longest_edge=768,
                vision_attention=type(model.model.vision_model.encoder.layers[0].self_attn).__name__,
                text_attention=type(model.model.text_model.layers[0].self_attn).__name__,
                **first)
    t0 = time.perf_counter()
    with tmp.open("x", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SMOL_FIELDS, lineterminator="\n")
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
