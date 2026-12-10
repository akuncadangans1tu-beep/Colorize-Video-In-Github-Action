#!/usr/bin/env python3
"""Colorize video hitam-putih -> berwarna. CPU-only, ramah GitHub-hosted runner."""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np


def log(msg):
    print(msg, flush=True)


def load_net(prototxt, caffemodel, pts):
    net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    hull = np.load(pts).astype(np.float32).transpose().reshape(2, 313, 1, 1)
    net.getLayer(net.getLayerId("class8_ab")).blobs = [hull]
    net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [
        np.full((1, 313), 2.606, np.float32)
    ]
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--prototxt", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--pts", required=True)
    p.add_argument("--width", type=int, default=0, help="0 = resolusi asli")
    p.add_argument("--start", type=float, default=0, help="mulai detik ke-")
    p.add_argument("--max-seconds", type=float, default=0, help="0 = sampai habis")
    p.add_argument("--smooth", type=float, default=0.7, help="0..0.9 anti-flicker")
    p.add_argument("--motion", type=float, default=6.0, help="sensitivitas gerak")
    p.add_argument("--sat", type=float, default=1.15, help="pengali saturasi")
    p.add_argument("--crf", type=int, default=20)
    p.add_argument("--preset", default="veryfast")
    a = p.parse_args()

    cv2.setNumThreads(os.cpu_count() or 2)
    net = load_net(a.prototxt, a.model, a.pts)

    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        sys.exit("ERROR: tidak bisa membuka video input")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1:
        fps = 25.0
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ow, oh = sw, sh
    if a.width and 0 < a.width < sw:
        ow = a.width - (a.width % 2)
        oh = int(round(sh * ow / sw))
        oh -= oh % 2
        oh = max(oh, 2)

    start_frame = int(a.start * fps)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    limit = int(a.max_seconds * fps) if a.max_seconds > 0 else 0
    target = limit if limit else max(total - start_frame, 0)

    log(f"Input {sw}x{sh} @{fps:.3f}fps, {total} frame | Output {ow}x{oh}")
    log(f"Proses {target if target else '?'} frame (start={a.start}s)")

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{ow}x{oh}", "-r", f"{fps:.6f}", "-i", "pipe:0",
        "-i", a.input,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", "-shortest",
        a.output,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    prev_ab = None
    prev_l = None
    n = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if (ow, oh) != (sw, sh):
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)

        rgb = frame[:, :, ::-1].astype(np.float32) / 255.0
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
        L = lab[:, :, 0]

        small = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        l_small = cv2.cvtColor(small, cv2.COLOR_RGB2Lab)[:, :, 0]

        net.setInput(cv2.dnn.blobFromImage(l_small - 50.0))
        ab = net.forward()[0].transpose((1, 2, 0))   # (ah, aw, 2); input 224 -> 56x56
        ah, aw = ab.shape[:2]
        if n == 0:
            log(f"Resolusi output model: {aw}x{ah} (2 kanal ab)")

        # L referensi disamakan dengan resolusi ab, bukan dipaksa 224x224
        l_ref = cv2.resize(L, (aw, ah), interpolation=cv2.INTER_AREA)

        # Anti-flicker: rata-ratakan ab antar frame, tapi jangan di area bergerak
        if a.smooth > 0 and prev_ab is not None and prev_ab.shape == ab.shape:
            d = np.abs(l_ref - prev_l)
            if float(d.mean()) > 25.0:      # scene cut -> reset
                prev_ab = None
            else:
                w = (np.exp(-d / max(a.motion, 1e-3)) * a.smooth)[:, :, None]
                ab = w * prev_ab + (1.0 - w) * ab
        prev_ab, prev_l = ab, l_ref

        ab_full = cv2.resize(ab, (ow, oh), interpolation=cv2.INTER_CUBIC) * a.sat
        out_lab = np.concatenate([L[:, :, None], ab_full], axis=2).astype(np.float32)
        out_rgb = cv2.cvtColor(out_lab, cv2.COLOR_Lab2RGB)
        out_bgr = (np.clip(out_rgb, 0.0, 1.0)[:, :, ::-1] * 255.0).astype(np.uint8)

        try:
            proc.stdin.write(out_bgr.tobytes())
        except BrokenPipeError:
            sys.exit("ERROR: ffmpeg mati di tengah jalan (lihat log di atas)")

        n += 1
        if n % 50 == 0:
            el = time.time() - t0
            rate = n / el
            eta = (target - n) / rate if target else 0
            log(f"{n} frame | {rate:.2f} fps | elapsed {el/60:.1f}m | ETA {eta/60:.1f}m")

        if limit and n >= limit:
            break

    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        sys.exit(f"ERROR: ffmpeg exit {rc}")
    if n == 0:
        sys.exit("ERROR: tidak ada frame yang diproses")

    size = os.path.getsize(a.output) / 1e6
    log(f"Selesai: {n} frame dalam {(time.time()-t0)/60:.1f} menit -> {a.output} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
