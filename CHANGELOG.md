# Changelog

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
