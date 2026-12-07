# Runs in the Colab kernel (colab exec -f) while the detached chain runs, so the kernel is not idle.
# Colab CLI: "Sessions stay alive as long as the kernel is active". Every lost session so far died 21-28 min after
# the last kernel execution (the chain runs under nohup, outside the kernel). Prints a line every 60 s; ends at
# CHAIN_DONE, when chain4.sh is no longer running, or after 50 min.
import os, subprocess, time

t0 = time.time()
while time.time() - t0 < 50 * 60:
    s = open('/content/chain.log').read().strip() if os.path.exists('/content/chain.log') else ''
    if 'CHAIN_DONE' in s:
        break
    running = subprocess.run(['pgrep', '-f', 'chain4.sh'], capture_output=True).returncode == 0
    if not running and time.time() - t0 > 120:
        print('chain4.sh not running', flush=True)
        break
    print('keepalive', int(time.time() - t0), s.splitlines()[-1] if s else '', flush=True)
    time.sleep(60)
print('keepalive end', int(time.time() - t0), flush=True)
