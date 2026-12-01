# Changelog

## 0.13.0

Much less morphing: fixes for mosaics that sit close together, merge or split, and for kiyo-ltx's chunk seams.

### Fixes

- No more morphing on still shots where two mosaics sit close together: a weak box spanning both no longer splits the restoration in two
- When two mosaics merge into one, or one separates into two, the restoration fades across over 12 frames where the two areas overlap, instead of switching in one frame
- A mosaic the detector half-misses for a single frame no longer flashes back for that frame
- kiyo-ltx: no more details drawn twice where its 3-second chunks overlap (an eye or a nail changing mid-blend); each chunk continues from the previous one

## 0.12.3

### Fixes

- Less GPU memory at the start of each batch: 4K and VR videos stalled or ran out of GPU memory partway on 24 GB cards
- On Linux (not WSL), PyTorch hands unused GPU memory back on long runs ([GPU memory](https://github.com/treehog2/kukkiri/blob/main/docs/linux.md#gpu-memory))

## 0.12.2

### Fixes

- kiyo-ltx: no faint bright rim or soft band around the restored areas ([#8](https://github.com/treehog2/kukkiri/issues/8), thanks to @sh202603 for the measurements and the fix)
- kiyo-ltx on 8-12 GB GPUs uses about 2 GB less GPU memory near the end of a restore, which ran out on some cards ([#7](https://github.com/treehog2/kukkiri/issues/7))

## 0.12.1

### Fixes

- Black restored areas on GTX 16-series and Quadro T-series GPUs (T400 to T2000): kiyo now runs in full precision on them (slower)
- kiyo-v4 on 6 GB GPUs no longer runs out of GPU memory

## 0.12.0

### Fixes

- New detector for restoration: finds more faint or partial mosaics
- The time left is closer to the real time on long videos and in kiyo-ltx's passes on smaller GPUs
- Less GPU memory in the detection step, which filled 8 GB cards

### Improvements

- Log files: the RAM line works on Windows, no folder paths in the settings, no repeated progress lines, and no warning about the detector "not optimized for inference"
- The Windows guide and the download sizes are up to date

## 0.11.0

### Fixes

- kiyo-ltx on 8-15 GB GPUs no longer runs out of memory on long videos ([#3](https://github.com/treehog2/kukkiri/issues/3), thanks to @sh202603 for finding the cause)
- Long videos no longer slow down or stall on 16 GB GPUs: kiyo-ltx uses less GPU memory, and memory no longer builds up from one part to the next
- Model downloads continue where they stopped after a dropped connection, instead of starting over ([#5](https://github.com/treehog2/kukkiri/issues/5))
- kiyo-ltx on GPUs under 15 GB uses much less temporary disk space, and checks there is enough before starting

### Improvements

- Every run saves a log file in `%LOCALAPPDATA%\kukkiri\logs` (Windows) or `~/.cache/kukkiri/logs`. It lists your GPU, RAM and versions, and hides your folder and video names. Please attach it when reporting a problem
- Error messages say what to try next
- The time left is estimated from the first restored frames, and "preparing" is shown until then
