"""Stand-in for glimmer_worker speaking its stdin/stdout protocol, for tests without a GPU.

argv: <model_dir> <max_ctx>. Behaviour comes from the JSON file in $FAKE_WORKER_PLAN:
  {"mode": "ok" | "die_before_ready" | "die_mid" | "cuda_error" | "ignore_quit" | "ignore_term" | "malformed_t" | "malformed_done",
   "replies": [{"ids": [...], "stop": "eos"}, ...],   # one per GEN call; the last one repeats
   "delay": 0.0,                                      # seconds between tokens
   "old_done": false}                                 # true: DONE without stop= (workers before the Linux port)
Like src/worker/command_reader.hpp, stdin is read on a thread so that CANCEL stops the running generation; a late
CANCEL does nothing. Every line received is appended to $FAKE_WORKER_LOG, and "#done <n> <stop>" after each DONE.
"""
import json
import os
import queue
import signal
import sys
import threading
import time


def main():
    plan = json.load(open(os.environ["FAKE_WORKER_PLAN"]))
    log = open(os.environ["FAKE_WORKER_LOG"], "a")
    mode = plan.get("mode", "ok")
    delay = float(plan.get("delay", 0.0))
    max_ctx = int(sys.argv[2])
    if mode == "die_before_ready":
        sys.stderr.write("[GLIMMER] This build has no kernel image for sm_89 (no kernel image is available)\n")
        sys.stderr.flush()
        sys.exit(3)
    if mode == "ignore_term":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    commands = queue.Queue()
    state = {"read": 0, "cancelled": 0}

    def read_loop():
        for line in sys.stdin:
            log.write(line)
            log.flush()
            line = line.strip()
            if not line:
                continue
            if line == "CANCEL":
                state["cancelled"] = state["read"]
                continue
            state["read"] += 1
            commands.put(line)
            if line == "QUIT":
                return
        commands.put(None)

    threading.Thread(target=read_loop, daemon=True).start()
    sys.stderr.write("[GLIMMER] Engine READY: dflash2=ON (df_lm=1b,res=24) | free_vram=5.10 / 22.03 GiB\n")
    sys.stderr.flush()
    print("READY", flush=True)

    current = calls = 0
    while (line := commands.get()) is not None:
        current += 1
        parts = line.split()
        if parts[0] == "QUIT":
            if mode in ("ignore_quit", "ignore_term"):
                time.sleep(3600)
            return 0
        if parts[0] == "CLEAR_IMGS":
            print("IMG_CLEARED", flush=True)
            continue
        if parts[0] == "IMG":
            print("IMG_OK 7", flush=True)
            continue
        if parts[0] not in ("GEN", "GENS", "GENX"):
            continue
        max_new = int(parts[1])
        prompt = parts[{"GEN": 2, "GENS": 4, "GENX": 7}[parts[0]]:]
        if not prompt or len(prompt) >= max_ctx - 2 or max_new <= 0:
            print("DONE 0 0.0 stop=invalid", flush=True)
            continue
        reply = plan["replies"][min(calls, len(plan["replies"]) - 1)]
        calls += 1
        stop = reply.get("stop", "eos")
        n = 0
        for t in reply["ids"]:
            if n >= max_new:
                stop = "length"
                break
            if state["cancelled"] >= current:
                stop = "cancel"
                break
            if mode == "die_mid" and n == 2:
                sys.stderr.write("[GLIMMER] CUDA error: an illegal memory access was encountered\n")
                sys.stderr.flush()
                os._exit(1)
            if mode == "malformed_t" and current == 1 and n == 0:
                print("T notanint", flush=True)
            else:
                print(f"T {t}", flush=True)
            n += 1
            time.sleep(delay)
        if mode == "cuda_error":
            sys.stderr.write("[GLIMMER] CUDA error during generation: unspecified launch failure\n")
            sys.stderr.flush()
            stop = "error"
        suffix = "" if plan.get("old_done") else f" stop={stop}"
        # Logged before DONE: once the bridge reads DONE, a test may read the log.
        log.write(f"#done {n} {stop}\n")
        log.flush()
        if mode == "malformed_done" and current == 1:
            print(f"DONE {n} bad (rounds=3 avg_acc=4.00){suffix}", flush=True)
        else:
            print(f"DONE {n} 123.45 (rounds=3 avg_acc=4.00){suffix}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
