#!/usr/bin/env python3
"""Run the Duino-Coin web miner headless, using WebGPU (GPU mining).

Usage:
  python run_miner.py

The username is fixed in DEFAULT_USER. The mining key is read from duco_key.txt
next to this script (one line, nothing else). Keep that file private.

Environment variables (all optional):
  DUCO_USER      Duino-Coin username (default: DEFAULT_USER)
  DUCO_KEY       mining key (overrides duco_key.txt)
  DUCO_RIG       rig name (optional)
  DUCO_CHANNEL   'chrome' to use an installed Google Chrome. Default: Playwright's Chromium
  DUCO_PORT      local port for the miner page (default 8000)
  DUCO_NO_PROXY  set to 1 to start the browser without a proxy

Setup (once):
  pip install playwright
  python -m playwright install chromium     # skip if you use DUCO_CHANNEL=chrome

Stop with Ctrl+C.
"""
import getpass
import http.server
import os
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get('DUCO_PORT', '8000'))
DEFAULT_USER = 'roshan_kc'
KEY_FILE = ROOT / 'duco_key.txt'  # plain-text file holding only the mining key


def load_key():
    """Mining key: DUCO_KEY env var, else duco_key.txt next to this script, else asked for."""
    key = os.environ.get('DUCO_KEY')
    if key:
        return key
    if KEY_FILE.exists():
        return KEY_FILE.read_text(encoding='utf-8').strip()
    return getpass.getpass('Mining key (hidden): ')


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, *args):
        pass  # keep the console clean


def start_server():
    httpd = http.server.ThreadingHTTPServer(('127.0.0.1', PORT), QuietHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main():
    user = os.environ.get('DUCO_USER', DEFAULT_USER)
    key = load_key()
    rig = os.environ.get('DUCO_RIG', '')
    if not user:
        sys.exit('A username is required.')

    # WebGPU needs these flags. --force_high_performance_gpu asks for the discrete GPU on laptops.
    args = [
        '--enable-unsafe-webgpu',
        '--enable-features=Vulkan',
        '--force_high_performance_gpu',
    ]
    if os.environ.get('DUCO_NO_PROXY') == '1':
        args.append('--no-proxy-server')
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        args.append('--no-sandbox')  # Chrome refuses to run as root without this

    launch = {'headless': True, 'args': args}
    if os.environ.get('DUCO_CHANNEL'):
        launch['channel'] = os.environ['DUCO_CHANNEL']

    server = start_server()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch)
            try:
                page = browser.new_page()
                page.goto(f'http://127.0.0.1:{PORT}/webminer.html')
                page.fill('#usernameinput', user)
                page.fill('#riginput', rig)
                page.fill('#keyinput', key)
                page.fill('#threadsinput', '1')  # one thread = the GPU worker
                page.click('#minebuttonclass')

                # Wait for the GPU check result in the miner log
                page.wait_for_function(
                    "document.getElementById('minerlog').innerText.includes('WebGPU')",
                    timeout=60000,
                )
                first = [l for l in page.inner_text('#minerlog').split('\n') if 'WebGPU' in l]
                print(first[0].strip() if first else 'WebGPU status not found')
                if first and ('unavailable' in first[0] or 'not available' in first[0]):
                    sys.exit('WebGPU is not available in this browser. Stopping.')

                print('Mining. Press Ctrl+C to stop.')
                while True:
                    time.sleep(30)
                    lines = [l for l in page.inner_text('#minerlog').split('\n') if l.strip()]
                    shares = page.inner_text('#shares')
                    rate = page.inner_text('#hashrate')
                    print(f'shares {shares} | hashrate {rate} | last: {lines[-1] if lines else ""}')
                    stopped = [l for l in lines if 'Mining stopped' in l]
                    if stopped:
                        print('Stopped:', stopped[-1].strip())
                        break
            except KeyboardInterrupt:
                print('Stopping.')
            finally:
                try:
                    browser.close()
                except Exception:
                    pass  # browser already gone (e.g. the process was killed)
    finally:
        server.shutdown()


if __name__ == '__main__':
    main()
