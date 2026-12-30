#!/usr/bin/env python3
"""Headless end-to-end Talos producer -> real detector/tracker/hero executable.
No simulator files or hardware devices are touched. Optional --image tests a real target.
"""
import argparse
import json
import mmap
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
import time
import yaml
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META_SIZE = 3712
PIXELS = 1440*1080*3

def publish(meta, base, value):
    # One publisher/consumer; consumer uses CAS. Publisher commits via native libatomic.
    index = meta[base+1]
    meta[base+64+index*len(value):base+64+(index+1)*len(value)] = value
    import ctypes
    if not hasattr(publish, "atomic"):
        publish.atomic = ctypes.CDLL("libatomic.so.1")
        publish.swap = getattr(publish.atomic, "__atomic_exchange_1")
        publish.swap.argtypes = (ctypes.c_void_p, ctypes.c_uint8, ctypes.c_int)
        publish.swap.restype = ctypes.c_uint8
    address = ctypes.addressof(ctypes.c_uint8.from_buffer(meta, base))
    meta[base+1] = publish.swap(address, index | 128, 4) & 3

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--image", help="Video path; use frame 100 as a positive detector fixture")
    cli.add_argument("--camera-config", default=str(ROOT/'configs/hero.yaml'),
        help="Calibration and enemy_color of the optional input video")
    args = cli.parse_args()
    image = np.zeros((1080,1440,3),dtype=np.uint8)
    if args.image:
        video = cv2.VideoCapture(args.image)
        for _ in range(101):
            ok, image = video.read()
            if not ok: break
        video.release()
        if not ok or image.shape != (1080,1440,3): raise RuntimeError("Invalid target video frame")
    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB).tobytes()
    with tempfile.TemporaryDirectory(prefix="dge_hero_smoke_") as temp:
        prefix = str(Path(temp)/"ipc")
        overlay_receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        overlay_receiver.bind(('127.0.0.1', 0))
        overlay_receiver.setblocking(False)
        overlay_port = overlay_receiver.getsockname()[1]
        overlay_packets = []
        published_times = {}
        with open(prefix+"_meta","w+b") as mf, open(prefix+"_image_pool","w+b") as pf:
            mf.truncate(META_SIZE); pf.truncate(PIXELS*3)
            with mmap.mmap(mf.fileno(),META_SIZE) as meta, mmap.mmap(pf.fileno(),PIXELS*3) as pixels:
                epoch = time.time_ns()
                struct.pack_into("<IIQQIII",meta,0,0x54414C05,2,epoch,epoch,1440,1080,0x4F505431)
                for base in (64,256,512,768,1024,1536): meta[base:base+3] = bytes((1,0,2))
                # Real demo intrinsics when testing a target; synthetic camera otherwise.
                K = [1000,1000,720,540]
                D = [0]*5
                if args.image:
                    demo = Path(args.camera_config)
                    # Demo frame was captured using standard3 intrinsics.
                    original = yaml.safe_load(demo.read_text())
                    km = original['camera_matrix']; K = [km[0],km[4],km[2],km[5]]
                    D = original['distort_coeffs']
                struct.pack_into('<Q9dII',meta,1728,epoch,*K,*D,1440,1080)
                output = Path(temp)/'telemetry.jsonl'
                profile = yaml.safe_load((ROOT/'configs/hero_sim.yaml').read_text())
                profile['simulation'].update(ipc=prefix, udp=0, overlay_udp=overlay_port, image_hz=0, jsonl=str(output))
                if args.image: profile['enemy_color'] = original['enemy_color']
                for key in ('classify_model', 'yolo11_model_path', 'yolov8_model_path', 'yolov5_model_path'):
                    profile[key] = str(ROOT/profile[key])
                config_path = Path(temp)/'config.yaml'
                config_path.write_text(yaml.safe_dump(profile))
                process = subprocess.Popen([str(ROOT/'build-hero-sim/hero_sim'), str(config_path), '--duration=7'], cwd=ROOT,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                try:
                    seq=0; deadline=time.monotonic()+10
                    while process.poll() is None and time.monotonic()<deadline:
                        while True:
                            try: overlay_packets.append(json.loads(overlay_receiver.recv(65536)))
                            except BlockingIOError: break
                        now=time.time_ns()
                        struct.pack_into('<Q',meta,16,now); struct.pack_into('<QB',meta,3648,now,1)
                        # Acknowledge commands exactly as the Rust consumer does.
                        if meta[1536]&128:
                            import ctypes
                            address=ctypes.addressof(ctypes.c_uint8.from_buffer(meta,1536))
                            if hasattr(publish,'swap'):
                                meta[1538] = publish.swap(address, meta[1538],4)&3
                        if not any(meta[b]&128 for b in (64,256,512,768,1024)):
                            pixels[:PIXELS]=rgb
                            for i in range(4):
                                q=(0.5,-0.5,0.5,-0.5) if i==3 else (1,0,0,0)
                                p=(0,0,0)
                                value=struct.pack('<Q3f4f4xQ16x',seq,*p,*q,now)
                                publish(meta,256+i*256,value)
                            publish(meta,64,struct.pack('<QQIIBB6x',seq,now,1440,1080,0,0))
                            published_times[seq] = now
                            seq+=1
                        time.sleep(0.025)
                    if process.poll() is None: process.send_signal(signal.SIGTERM)
                    logs=process.communicate(timeout=5)[0]
                finally:
                    if process.poll() is None: process.kill(); process.wait()
                if process.returncode: raise RuntimeError(logs)
                rows=[json.loads(s) for s in output.read_text().splitlines()]
                frames=[r for r in rows if 'frame' in r]
                if len({r['frame'] for r in frames})<10: raise RuntimeError(f'Too few frames: {len(frames)}\n{logs}')
                predictions = [p for p in overlay_packets if p.get('prediction') is not None]
                for packet in predictions:
                    if abs(packet['capture_time']-packet['decision_image_time']) > 1e-6:
                        raise RuntimeError('Prediction and image capture times differ')
                    if published_times.get(packet['frame']) != packet['image_timestamp_ns']:
                        raise RuntimeError('Overlay contains the wrong source image metadata')
                if args.image:
                    if len(predictions) < 10: raise RuntimeError('Too few matched-frame predictions')
                    if not any(r['control'] and r['tracker_state']=='tracking' for r in frames):
                        raise RuntimeError('Positive target never produced tracking/control: '+str(frames[-1]))
                elif any(r['fire_requested'] or r['control'] for r in rows):
                    raise RuntimeError('Blank images produced active commands')
                print(f"hero_sim full pipeline passed: frames={len({r['frame'] for r in frames})}, control_ticks={len(frames)}, controls={sum(r['control'] for r in frames)}, matched_previews={len(predictions)}, last={frames[-1]['reason']}")
if __name__=='__main__': main()
