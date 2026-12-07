# vm_keepalive.py for bb_chain.sh: runs in the Colab kernel (colab exec -f) while the detached chain runs, so the
# kernel is not idle (an idle kernel is reclaimed after ~21 min, README section 11). Prints a line every 60 s; ends
# at CHAIN_DONE, when bb_chain.sh is no longer running, or after 170 min.
import os, subprocess, time

t0 = time.time()
while time.time() - t0 < 170 * 60:
    s = open('/content/chain.log').read().strip() if os.path.exists('/content/chain.log') else ''
    if 'CHAIN_DONE' in s:
        break
    running = subprocess.run(['pgrep', '-f', 'bb_chain.sh'], capture_output=True).returncode == 0
    if not running and time.time() - t0 > 120:
        print('bb_chain.sh not running', flush=True)
        break
    print('keepalive', int(time.time() - t0), s.splitlines()[-1] if s else '', flush=True)
    time.sleep(60)
print('keepalive end', int(time.time() - t0), flush=True)
