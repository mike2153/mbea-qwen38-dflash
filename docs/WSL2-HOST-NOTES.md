# Windows/WSL2 host requirements and known pitfalls

Field notes from a working R9700 (gfx1201) install. Measured on one machine
(Xeon E5-2696 v3, 128 GB RAM, Radeon AI PRO R9700 32 GB), Windows 11 build 26300,
AMD driver 32.0.31044.16 (Adrenalin 26.10), WSL 2.x.

## 1. Windows build matters (WDDM 3.0 is broken, 3.2 verified)

`dxdiag` → Display Devices → **Driver Model**.

| Host | Result |
|---|---|
| Windows 11 21H2, build 22000 (WDDM 3.0) | stack unusable: ~0.1 tok/s |
| Windows 11 26H2, build 26300 (WDDM 3.2) | works: 128–137 tok/s decode, ~3000 tok/s prefill |
| Windows 11 22H2/23H2 (WDDM 3.1) | not tested |
| Windows 11 IoT Enterprise LTSC 2024, build 26100 (WDDM 3.2) | reference machine of `docs/BENCHMARKS.md` |

So 24H2-or-newer is the configuration everything was verified on — ours (26300) and the
repository's own benchmark host (LTSC 2024 / 26100). Whether WDDM 3.1 (22H2/23H2) is enough
for this stack is unknown; 21H2 is definitely not.

On 21H2 every *transposed* bf16/fp16 GEMM (`x @ w.t()`, i.e. every linear layer) took
3–5 s instead of ~2 ms, while square/NN GEMMs ran at 45–112 TFLOPS. Enabling
`AMD_LOG_LEVEL=3` showed the real error underneath:

```
devProgram.load() failed with buildLog=Error: AMD HSA Code Object loading failed:
HSA_STATUS_ERROR_OUT_OF_RESOURCES: The runtime failed to allocate the necessary resources.
hipModuleLoad: Returned hipErrorNoBinaryForGpu
```

So the Tensile TN library could not be loaded through the WSL/DXG bridge and hipBLASLt fell
back to an emergency kernel (~1.6 GFLOPs). After upgrading to build 26300 the same image,
the same driver and the same ROCDXG version give **TN 1.06 ms / 101 TF** and the full stack
runs. Unrelated things were ruled out by measurement: `TORCH_BLAS_PREFER_HIPBLASLT=0/1`,
drivers 26.7.1 and 26.10, `.wslconfig memory=32/64/100GB`, `--cpus 1/8/32`, container
pids/nofile/memlock limits, explicit `ROCBLAS_TENSILE_LIBPATH`/`HIPBLASLT_TENSILE_LIBPATH`,
symlinks from `library/gfx1201/*` into a flat `library/`, and replacing hipBLASLt with the
ROCm 10.0 build (`named symbol not found` — ABI mismatch).

Windows 11 22H2/23H2 (WDDM 3.1) was **not** tested; 24H2+ is the documented safe minimum.

## 2. WSL2 lifecycle: the server dies when the last `wsl.exe` client exits

WSL2 terminates the distribution when no `wsl.exe` session is attached, which stops the
container a few minutes after the start command returns. Measured symptom: the start reports
`Ready in 380 s` / `container: qwen38-dflash (running)`, and a few minutes later the container
is `Exited (0)` with a clean FastAPI shutdown in the log.

Keep a session alive for the lifetime of the server:

```powershell
Start-Process -WindowStyle Hidden -FilePath "$env:SystemRoot\System32\wsl.exe" `
  -ArgumentList '-d','Ubuntu-24.04','-u','root','--','sleep','infinity'
```

`nohup`/`setsid` *inside* WSL does not help — the VM goes away with the last client.

## 3. Every restart leaks VRAM: reset the VM, not just the container

`qwen38.sh stop` drains and removes the container, but the memory is not returned to the
host. The next start then sees free≈22 GiB instead of ~30.6 GiB, computes a context of
95–101k tokens, and the lifecycle refuses to serve it:

```
RuntimeError: Context 100912 is below 180000; cleanly stopped. Warm caches, then retry.
```

Working restart sequence:

```bash
wsl -d Ubuntu-24.04 -u root -- bash -lc "cd /mnt/d/LLM/mbea-qwen38-dflash && bash scripts/qwen38.sh stop"
wsl --shutdown            # required: only this returns the VRAM
# re-arm the keepalive from section 2, then:
wsl -d Ubuntu-24.04 -u root -- bash -lc "cd /mnt/d/LLM/mbea-qwen38-dflash && VRAM_RESERVE_GIB=0.5 VRAM_CAP=0.98 bash scripts/qwen38.sh start"
```

Observed context on clean boots: 198k–241k tokens. Host overhead also varies with the boot
(see section 5), so benchmark after every restart before blaming a configuration change.

Never `docker rm -f` a running server: it exits 255 and the next `start` aborts with
`GPU_RECOVERY_REQUIRED: abnormal shutdown (exit=255); container preserved`.

## 4. `--no-async-scheduling` must stay

Removing it kills the engine during drafter initialisation with exit 255 and no traceback
(the log ends after `[radiance.gdn] mode E kernel loaded ...`). Keep the flag.

## 5. Where the time goes at batch size 1

Engine telemetry (`gpu_worker.py ... rank0 steps=`), per decode step:

| Phase | ms |
|---|---|
| exec_model | 6.7–8.4 |
| sample_tok | 6.4–6.9 |
| drafter_tail | 5.3–8.5 |
| gpu_span (whole GPU part) | ~37 |
| **rpc_wait** (engine ↔ API server) | **20.4–24.5** |
| **out_wait** (detokenise/emit) | **19.6–23.8** |

Host IPC is ~40 ms of a ~55 ms step. It tracks the WSL boot, not the model: the same
configuration measured 20.4 ms and 24.4 ms on different boots, moving decode by ~10 %.
`processors=16` in `.wslconfig` makes it worse (22.8 ms, decode −15 %); keep 32.
Prefill is unaffected (3000–3049 tok/s) — when prefill holds and decode drops, look at
`rpc_wait`/`out_wait`, not at the GPU.

## 6. Drafter tuning that measured positive

`RADIANCE_FAST_DRAFT=1` + `RADIANCE_DRAFT_TAU=0.30` (depth stays 7):

| Variant | code | EN | RU | acceptance |
|---|---|---|---|---|
| baseline (`FAST_DRAFT=0`, `TAU=0.20`) | 122.8 | 68.2 | 63.3 | ~23 % |
| `num_speculative_tokens=4` | 105.3 | 68.3 | 59.7 | 35 % |
| depth 5 + `TAU=0.30` | 113.3 | 73.2 | 58.9 | 37 % |
| `TAU=0.30` alone | 122.6 | 68.1 | 63.4 | 23 % |
| **`FAST_DRAFT=1`** | 127.3–133.1 | 70.9–71.6 | 65.9–66.1 | 33 % |
| **`FAST_DRAFT=1` + `TAU=0.30`** | **135.0** | **71.7** | **66.5** | 28–32 % |

All variants measured back-to-back on the same host. Shortening the draft raises the
acceptance *rate* but loses accepted tokens per step, so it is a net loss on prose.
`--max-num-batched-tokens 4096` costs ~40k of context (activations and cudagraphs take ~3 GiB)
without helping decode; 2048 is the better trade.

## 7. Throughput reference

| Workload | tok/s |
|---|---|
| Rust code | 128–137 |
| English prose | 68–83 |
| Russian prose | 63–74 |
| Prefill | ~3000 |
| Context | 198k–241k |
| VRAM used | ~29.7 GiB of 31.7 GiB visible to WSL |

Prose varies the most because acceptance depends on how predictable the text is
(36 % on code vs 21–33 % on prose). Enabling Resizable BAR did not change the VRAM visible
to WSL (31.7 GiB before and after) and changed nothing measurable.
