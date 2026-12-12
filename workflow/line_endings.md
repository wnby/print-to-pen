# Input manifest byte identity

The [input list](../inputs.json) for the original six models and two collections had 242 CRLF line endings in the Windows measurement directory. Git stored LF when the file was first published. The decoder scripts hash the raw bytes of every dependency at run time. As a result, a raw-byte comparison against an older checkout would fail specifically for this manifest. The file used for measurement is unchanged.

| Representation | Bytes | SHA-256 |
|---|---:|---|
| [LF as previously stored](https://github.com/wnby/print-to-pen/blob/426bb40/inputs.json) | 7,213 | `47693e936fd539f558e92c1fa52787dedd7c2728c687f420f731740f5798a2b8` |
| CRLF as read and now distributed | 7,455 | `df8d4850a2368bc331def7886d2b1f1762a4d33570f2706fee21703d4f847665` |

Replacing every CRLF in the second file with LF gives the first **byte for byte**. No JSON token, artifact digest, revision or URL changed. We pinned this one file using [Git attributes](../.gitattributes) during the Qwen remainder run and before the SmolVLM tests. The ranking digest, inputs seen by the model and released logs are unchanged. The earlier [inventory](run_manifest.json) uses LF-normalized hashes by definition.

After a fresh checkout, this check requires only Python.

```sh
python -c "from pathlib import Path; import hashlib; a=Path('inputs.json').read_bytes(); print(hashlib.sha256(a).hexdigest(), hashlib.sha256(a.replace(bytes([13,10]),bytes([10]))).hexdigest())"
```
