"""
Retrack web app on Colab, start to finish: paste this whole file into ONE Colab cell and run it.

    Before running: Runtime > Change runtime type > T4 GPU (or better).

It mounts Google Drive, clones the repository (main branch) into /content/retrack and launches the web app
(colab/webapp.py): WILDTRACK restored from Drive, packages installed, in-memory database, WILDTRACK recordings as
recorded sources, checkpoints from Drive, an Admin and an End User, and a public link. The sign-in details and links
are printed at the end. The app runs while the cell runs; stop the cell to shut it down (the database is lost then).
Running the cell again stops the previous app, clones a fresh copy and starts over.
"""
import os
import subprocess

# ---------------------------------------------------------------- settings (the defaults are fine)
REPO_URL = 'https://github.com/rizwanmustafa/retrack.git'
BRANCH = 'main'
CHECKPOINT = None        # e.g. 'wildtrack_B0_s1' or a path; None = an R2 WILDTRACK run, else B0
CHECKPOINT_ROOTS = None  # None = MyDrive/retrack_results*, MyDrive/checkpoints, /content/checkpoints
REPLAY_RATE = 2          # frame sets per second; 2 = real time for WILDTRACK, 0 = as fast as inference allows
ADMIN_PASSWORD = None    # None = random, printed at the end
USER_PASSWORD = None     # None = random, printed at the end
PORT = 5000
TUNNEL = 'cloudflare'    # 'cloudflare' = public https link as well; 'none' = only the Colab link
BLOCK = True             # keep the cell (and the app) running until you stop it
DATA_ROOT = '/content/data'

# ---------------------------------------------------------------- stop an app started by an earlier run of this cell
if globals().get('_RETRACK_WEB') and callable(globals().get('shutdown')):
    print('stopping the web app from the previous run ...', flush=True)
    shutdown(_RETRACK_WEB)  # noqa: F821 (defined by colab/webapp.py in the notebook namespace)

# ---------------------------------------------------------------- Google Drive
from google.colab import drive  # noqa: E402

drive.mount('/content/drive')

# ---------------------------------------------------------------- clone
DEST = '/content/retrack'
os.chdir('/content')
subprocess.run(['rm', '-rf', DEST], check=True)
subprocess.run(['git', 'clone', '-q', '-b', BRANCH, REPO_URL, DEST], check=True)
print(subprocess.run(['git', '-C', DEST, 'log', '--oneline', '-1'], capture_output=True, text=True).stdout, flush=True)

# ---------------------------------------------------------------- launch (-i: the settings above are passed on)
get_ipython().run_line_magic('run', f'-i {DEST}/colab/webapp.py')  # noqa: F821
