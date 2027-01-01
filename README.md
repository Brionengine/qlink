# Quantum link

Quantum processors, NVIDIA GPUs and AMD processors working as one pool. Two IBM processors run our error-corrected circuits at the same time. As soon as either one
returns its read-outs, a DGX Spark GPU and two AMD EPYC servers share the decoding.

    python qlink.py check            how far away and how fast each machine is        free
    python qlink.py bench FILE       each machine alone, then all together            free
    python qlink.py rehearse         everything, with simulated quantum chips         free
    python qlink.py collect FOLDER   pick up jobs already sent, after a long queue    free
    python qlink.py run              both IBM processors                              SPENDS about 22 s of IBM time

## What it has to do with NVQLink

NVQLink is NVIDIA's open design for wiring a quantum chip's controller to a GPU, with answers in millionths of a second. It has a hardware part and a software part.

- **Used here:** the software part, NVIDIA's CUDA-Q Realtime (Apache 2.0, built from source). Its dispatcher serves every request on all three machines, in NVIDIA's message format.
- **Not here:** the hardware part. It needs a quantum controller and a special network card next to the chip. IBM's cloud processors don't offer that connection, so their read-outs
  arrive when a job has finished, not while it runs. Errors are corrected afterwards, not during the circuit.
- **Our own parts:** the transport (SSH instead of the special network), the sharing of work, and the decoder.

NVQLink and CUDA-Q are NVIDIA's. This is an independent project, not made or endorsed by NVIDIA, AMD or IBM.

With a controller in the same room, NVIDIA's network transport would replace ours. Our decoder takes about 0.45 ms for a single run on the GPU, so it would also have to become
several hundred times faster for correction while the circuit runs.

## Results, 1 January 2027

| 576,900 alarm patterns from a real IBM processor | Decoded per second, middle of the rounds | Lowest to highest |
|---|---|---|
| Each AMD EPYC server alone (4 threads), 3 rounds | about 24,000 | 24,000 to 35,000 |
| NVIDIA DGX Spark alone, 8 rounds | 114,000 | 63,000 to 123,000 |
| **All together**, 8 rounds | **129,000** | 99,000 to 147,000 |

- Together was about 13% faster than the GPU machine alone, and faster in 7 of 8 back-to-back pairs. The speed of the internet line changes a lot between rounds.
- Every machine gave the same answer for every pattern.
- The line is the limit, not the GPU: it computes about 580,000 a second, but it is 426 ms away.
- On 1,153,800 real runs the decoder got 3 wrong. The matching decoder used before got 2, so neither is shown to be better.
- Each protected qubit is one stored bit or superposition, guarded against one kind of error, in a line of 15 data qubits. These are not full logical qubits.
- This is ordinary computing that serves quantum processors. Nothing here makes other work faster by quantum means.

### The first real run

Both IBM processors got a job at the same time, and the whole pool decoded what came back. Nothing was discarded.

| Real processor | Protected qubits | At once | Wrong | Right |
|---|---|---|---|---|
| `ibm_kingston` | 230,760 | 3 | 2 | 99.999% |
| `ibm_fez` | 153,840 | 2 | 7 | 99.995% |
| **Both** | **384,600** | | **9** | **99.998%** |

- On the same read-outs, a majority vote without the checks got 220 wrong, and the matching decoder used before got 9, the same as this one.
- A single data qubit without correction was right about 90% of the time on `ibm_kingston` and 89% on `ibm_fez`.
- Each processor's read-outs were decoded in 4 to 6 seconds. The `ibm_kingston` job waited in IBM's queue and was picked up later with `qlink.py collect`.
- Raw read-outs and results: `runs/real-20270101-064719/`.

`run/` holds the evidence for each claim, with checksums. Server names were replaced by neutral ones.

## Setting it up

1. Get NVIDIA's sources, tested with commit `f3f8079`: `git clone https://github.com/NVIDIA/cuda-quantum`. Copy its `realtime` folder to the GPU machine and to the AMD server that compiles.
2. Copy the CUDA header files (`include/`, no driver needed) to `~/qlink/cudainc` on that AMD server.
3. Copy `deploy/hosts.example` to `deploy/hosts` and `machines.example.json` to `machines.json`, and put in your own machines. They must be reachable by SSH with a key.
4. Run `deploy/all.sh`, then `python qlink.py check`. Python needs NumPy; the tests need pytest and a built `local/qlink-node`.
5. `python qlink.py bench runs/real-alarms-bench.npz` repeats the table above.

`run`, `collect` and `rehearse` also need the Brion QEC package, which builds the circuits and is **not part of this repository**. Everything else works without it.

## Parts

- `node/sweep.h`: the decoder, one source for GPUs and processors. It adds up every explanation of the alarms in its error model instead of picking the likeliest one.
- `node/gpu.cu`, `node/cpu.cpp`: run it on an NVIDIA GPU, or 8 runs at a time on each core of an AMD processor.
- `node/node.cpp`: the program on each machine: wire, NVIDIA's dispatcher, decoder. It opens no network port.
- `qlink.py`: connects everything, learns the noise from the alarms alone, shares out the work, and hands a lost machine's work to the others.
- `deploy/all.sh`: builds and installs the node program.
- `tests/`: the decoder against the exact sum over all errors, nonsense requests, a machine that fails in the middle of its work.

## License

MIT, see `LICENSE`. It covers the files in this repository. NVIDIA's CUDA-Q Realtime is not included here: you download it yourself, and it has its own license (Apache 2.0).
