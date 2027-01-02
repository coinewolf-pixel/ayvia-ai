# SD node memory on CPU

`ayvia-sd-node` shares a 30 GiB CPU host with Ollama 7B. A live `/edit` at 00:39 was killed by the memory cgroup:

```
Memory cgroup out of memory: Killed process (python) anon-rss:20864888kB
```

The unit then had only `MemoryMax=20G`. After restart the log showed `OpenVINO ready | img2img=openvino`.

## What the node does now

- OpenVINO img2img is built with `from_pipe`, so it reuses the compiled txt2img weights.
- A second OpenVINO `from_pretrained` copy is never loaded beside the first.
- If OpenVINO img2img is unavailable, the node unloads OpenVINO, loads one PyTorch pipeline, runs `/edit`, then unloads PyTorch and restores OpenVINO.
- `/edit` working resolution is capped at 1024 px on CPU (`SD_EDIT_MAX_SIDE` can lower it; generate stays on the native 1216 SDXL bucket).
- Generate and edit stay serialized on one lock. Image decode for `/edit` happens inside that lock.
- After every request the node drops temporaries, runs `gc.collect()`, and `malloc_trim`.
- `/status` reports `rss_mb`, `hwm_mb`, `peak_generate_rss_mb`, `peak_edit_rss_mb`, and `peak_lineart_rss_mb`.
- `POST /lineart` runs the ~17 MB Informative Drawings CPU annotator under the same lock. The weights stay loaded (`LINEART_KEEP_MODEL=1`). Fetch them with `bash deploy/fetch-lineart-models.sh`.

## systemd limits

Repo unit `deploy/ayvia-sd-node.service`:

```
MemoryHigh=15G
MemoryMax=18G
```

`MemoryHigh` starts reclaim before the hard cap. `MemoryMax=18G` leaves RAM for Ollama, the AYVIA server, and the OS.

## Live drop-in

The repo unit uses `MemoryHigh=15G` and `MemoryMax=18G` for a fresh install. On the live host, keep the current drop-in at `MemoryHigh=22G` and `MemoryMax=24G` until `/status` peaks are measured. Do not lower that live drop-in to 15G/18G before those peaks are known.

If the installed unit still has `MemoryMax=20G`, do not edit the vendor file by hand. Add the override:

```bash
sudo mkdir -p /etc/systemd/system/ayvia-sd-node.service.d
sudo cp deploy/ayvia-sd-node.service.d/memory.conf /etc/systemd/system/ayvia-sd-node.service.d/memory.conf
sudo systemctl daemon-reload
sudo systemctl restart ayvia-sd-node.service
systemctl show ayvia-sd-node.service -p MemoryHigh -p MemoryMax
```

The drop-in lives at `deploy/ayvia-sd-node.service.d/memory.conf`.

## Measured RSS

This Cloud Agent VM has no RealVisXL / OpenVINO weights and no running sd-node, so generate/edit peak RSS could not be measured here. After deploy, read the live peaks with:

```bash
curl -s http://127.0.0.1:7860/status
```

The 00:39 kill is the measured failure: `/edit` reached 20864888 kB anonymous RSS under `MemoryMax=20G`.
