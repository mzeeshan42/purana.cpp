"""
monitor.py - read the ESP32-C6 serial output (and optionally send one prompt).
usage: python tiny/monitor.py [--port COM6] [--seconds 60] [--prompt "text"] [--reset]
"""
import argparse, sys, time
import serial

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="COM6"); ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--prompt", default=None); ap.add_argument("--reset", action="store_true")
a = ap.parse_args()
s = serial.Serial()
s.port, s.baudrate, s.timeout = a.port, 115200, 0.2
s.dtr = False; s.rts = False
s.open()
if a.reset:   # ESP32 USB-Serial/JTAG: pulse RTS to reboot so we see the start-up banner
    s.rts = True; time.sleep(0.1); s.rts = False
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
t0, sent, buf = time.time(), False, b""
while time.time() - t0 < a.seconds:
    d = s.read(512)
    if d:
        buf += d
        sys.stdout.write(d.decode("utf-8", "replace")); sys.stdout.flush()
        if a.prompt and not sent and b"Type a prompt" in buf:
            time.sleep(0.3); s.write((a.prompt + "\n").encode()); sent = True
s.close()
