"""
Colab: run the Retrack web application on the WILDTRACK recordings with a trained checkpoint.

    !rm -rf /content/retrack && git clone -q https://github.com/rizwanmustafa/retrack.git /content/retrack
    %run -i /content/retrack/colab/webapp.py

What it does:
  1. mounts Drive, restores WILDTRACK into /content/data (as colab/train_eval.py does) and installs the packages
  2. starts the web app with the in-memory database (mongomock): nothing is saved once the cell stops
  3. registers the WILDTRACK recordings as RECORDED sources, links the WILDTRACK checkpoints found on Drive into the
     checkpoint folder, and creates an Admin, an approved End User with the WILDTRACK calibration, and an active
     checkpoint, so a session can be started right away
  4. prints a public HTTPS link (Cloudflare quick tunnel) and the Colab-only link, plus the sign-in details

The app runs while the cell runs. Stop the cell to shut it down. Running the cell again starts over with an empty
database. A GPU runtime is needed for inference at a usable speed (a T4 is enough).

Settings: define any of these in the cell before the %run line to change them.
    CHECKPOINT      checkpoint to activate: a path, or a unique part of one   default: an R2 WILDTRACK run, else B0
    CHECKPOINT_ROOTS  folders searched for *.ckpt   default: MyDrive/retrack_results*, MyDrive/checkpoints,
                                                    /content/checkpoints (MultiviewX checkpoints are skipped)
    REPLAY_RATE     frame sets per second read from a recording; 2 = real time for WILDTRACK, 0 = as fast as
                    inference allows                                               default 2
    ADMIN_PASSWORD, USER_PASSWORD   default: random, printed below
    PORT            default 5000
    TUNNEL          'cloudflare' (public link, anyone with it can reach the sign-in page) or 'none' (only the
                    Colab link, which opens only in your own browser while you are signed in to Colab)
    BLOCK           True keeps the cell running (and the app up) until you stop it        default True
    DATA_ROOT       where WILDTRACK is restored                                     default /content/data
"""
import glob
import importlib
import io
import json
import os
import os.path as osp
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '/content/retrack/colab')
from common import DATA, DRIVE, REPO, ensure_dataset, in_colab, mount_drive, pip_install, sh  # noqa: E402

g = globals()
DATA_ROOT = g.get('DATA_ROOT', DATA)
CHECKPOINT = g.get('CHECKPOINT', None)
CHECKPOINT_ROOTS = g.get('CHECKPOINT_ROOTS', None)
REPLAY_RATE = float(g.get('REPLAY_RATE', 2))
ADMIN_PASSWORD = g.get('ADMIN_PASSWORD') or secrets.token_urlsafe(9)
USER_PASSWORD = g.get('USER_PASSWORD') or secrets.token_urlsafe(9)
PORT = int(g.get('PORT', 5000))
TUNNEL = g.get('TUNNEL', 'cloudflare')
BLOCK = g.get('BLOCK', True)

WEBAPP = osp.join(REPO, 'webapp')
WORK = '/content/retrack_webapp' if in_colab() else osp.join(REPO, 'webapp', 'instance', 'colab')
CKPT_DIR = osp.join(WORK, 'checkpoints')
SOURCES_FILE = osp.join(WORK, 'recorded_sources.json')
CALIBRATION_ZIP = osp.join(WORK, 'wildtrack-calibration.zip')
CLOUDFLARED = '/usr/local/bin/cloudflared'
CLOUDFLARED_URL = 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'
ADMIN = dict(username='admin', email='admin@example.com')
USER = dict(name='Demo Operator', username='operator', email='operator@example.com')
# The web app's own packages; Colab's numpy, Pillow and torch are kept as they are.
WEB_PACKAGES = ['Flask>=3.0', 'Flask-WTF>=1.2', 'pymongo>=4.8', 'reportlab>=4.2', 'mongomock>=4.1', 'waitress>=3.0']


# ------------------------------------------------------------------ previous run of this cell
def shutdown(state):
    """Stops the active session, the web server and the tunnel of an earlier run of this cell."""
    if not state:
        return
    try:
        state['app'].extensions['retrack_engine'].shutdown()
    except Exception as e:  # noqa: BLE001
        print(f'stopping the active session failed: {e}')
    server = state.get('server')
    if server is not None:
        server.close()
        for channel in list(state['sockets'].values()):  # open browser connections end the server loop
            channel.close()
        server.task_dispatcher.shutdown()
    tunnel = state.get('tunnel')
    if tunnel is not None and tunnel.poll() is None:
        tunnel.terminate()
    state.clear()


shutdown(g.get('_RETRACK_WEB'))
_RETRACK_WEB = {}


# ------------------------------------------------------------------ data, packages
def checkpoint_roots():
    if CHECKPOINT_ROOTS:
        return [CHECKPOINT_ROOTS] if isinstance(CHECKPOINT_ROOTS, str) else list(CHECKPOINT_ROOTS)
    roots = sorted(glob.glob(f'{DRIVE}/retrack_results*')) + [f'{DRIVE}/checkpoints', '/content/checkpoints']
    return [r for r in roots if osp.isdir(r)]


def find_checkpoints():
    """WILDTRACK checkpoints under the roots, as (name shown in the app, path). The name is
    <results folder>/<run>/<file>, e.g. retrack_results_r2/wildtrack_R2_s1/last.ckpt."""
    found = {}
    for root in checkpoint_roots():
        for path in sorted(glob.glob(osp.join(root, '**', '*.ckpt'), recursive=True)):
            if '/preflight/' in path or 'multiviewx' in path.lower():
                continue
            parts = osp.relpath(path, root).split(os.sep)
            if 'runs' in parts[:-1]:
                i = len(parts) - 1 - parts[::-1].index('runs')
                parts = [parts[i + 1], parts[-1]] if i + 2 < len(parts) else parts
            name = osp.join(osp.basename(root.rstrip('/')), *parts)
            if name in found:  # two versions of one run: keep them apart by their full relative path
                name = osp.join(osp.basename(root.rstrip('/')), osp.relpath(path, root))
            found[name] = path
    if CHECKPOINT and osp.isfile(str(CHECKPOINT)) and str(CHECKPOINT) not in found.values():
        found[osp.join('selected', osp.basename(CHECKPOINT))] = CHECKPOINT
    return found


def link_checkpoints(found):
    """The app scans its checkpoint folder; the files stay on Drive and are only linked there."""
    if osp.isdir(CKPT_DIR):
        for dirpath, _, files in os.walk(CKPT_DIR, topdown=False):
            for f in files:
                os.remove(osp.join(dirpath, f))
            os.rmdir(dirpath)
    for name, path in found.items():
        os.makedirs(osp.dirname(osp.join(CKPT_DIR, name)), exist_ok=True)
        os.symlink(path, osp.join(CKPT_DIR, name))


def recorded_sources(wildtrack):
    """The WILDTRACK recording as RECORDED sources (webapp/docs/RECORDED_SOURCES.md). Images are named by frame
    index (00000000.png, 00000005.png, ...) at 10 indices per second, so one frame set every 0.5 s."""
    common = {'path': osp.join(wildtrack, 'Image_subsets'),
              'cameraFolders': {'CVLab1': 'C1', 'CVLab2': 'C2', 'CVLab3': 'C3', 'CVLab4': 'C4',
                                'IDIAP1': 'C5', 'IDIAP2': 'C6', 'IDIAP3': 'C7'},
              'frameRate': 10, 'startTime': '2017-01-01T00:00:00Z', 'replayRate': REPLAY_RATE}
    return {'sources': [
        dict(common, id='wildtrack-test', frameRange=[1800, 1995],
             name='WILDTRACK test split: frames 1800-1995, 40 frame sets (not used for training)'),
        dict(common, id='wildtrack-full', frameRange=[0, 1995],
             name='WILDTRACK full recording: frames 0-1995, 400 frame sets (the first 360 were used for training)'),
    ]}


def calibration_bundle(wildtrack):
    """Calibration bundle of the WILDTRACK rig, as webapp/scripts/make_calibration_bundle.py builds it."""
    from retrack_web import scene
    from retrack_web.calibration import extrinsic_name, intrinsic_name
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json', json.dumps({'coordinateConvention': scene.COORDINATE_CONVENTION,
                                                'translationUnit': scene.TRANSLATION_UNIT}, indent=1))
        for camera in scene.CAMERA_ORDER:
            for name in (intrinsic_name(camera), extrinsic_name(camera)):
                z.write(osp.join(wildtrack, 'calibrations', name), name)
    return buf.getvalue()


# ------------------------------------------------------------------ app
def build_app():
    # Fresh imports, so a `git pull` in /content/retrack takes effect when the cell is run again
    for name in [m for m in sys.modules if m == 'retrack_web' or m.startswith('retrack_web.')]:
        del sys.modules[name]
    if WEBAPP not in sys.path:
        sys.path.insert(0, WEBAPP)
    importlib.invalidate_caches()
    from retrack_web import create_app
    return create_app({
        'SECRET_KEY': secrets.token_hex(32),
        'MONGO_URI': 'mongomock://localhost',  # in-memory database
        'MONGO_DB': 'retrack',
        'CHECKPOINT_DIR': CKPT_DIR,
        'RECORDED_SOURCES_FILE': SOURCES_FILE,
        'WORLDTRACK_DIR': osp.join(REPO, 'WorldTrack'),
        'INFERENCE_DEVICE': 'auto',
    })


def checkpoint_order(docs):
    """CHECKPOINT first if given; otherwise R2 runs, then B0 runs, then the rest."""
    if CHECKPOINT:
        key = str(CHECKPOINT)
        hits = [d for d in docs if key in d['fileName'] or key == d['filePath'] or
                (osp.isfile(key) and osp.realpath(d['filePath']) == osp.realpath(key))]
        if not hits:
            print(f'CHECKPOINT {CHECKPOINT!r} matches none of the checkpoints found; choosing one instead.')
        return hits + [d for d in docs if d not in hits]

    def rank(d):
        name = d['fileName']
        return (0 if '_R2_' in name else 1 if '_B0_' in name else 2, name)
    return sorted(docs, key=rank)


def seed(app, calibration_zip):
    """Admin, approved End User with the WILDTRACK calibration, active checkpoint."""
    from flask import g as flask_g
    from retrack_web.db import get_db
    from retrack_web.errors import AppError
    from retrack_web.security import ADMIN as ADMIN_ROLE
    from retrack_web.security import END_USER, Principal
    from retrack_web.services import accounts, calibrations, checkpoints

    with app.test_request_context():
        admin_doc = accounts.create_admin(ADMIN['username'], ADMIN['email'], ADMIN_PASSWORD)
        admin = Principal(admin_doc['_id'], ADMIN_ROLE, admin_doc['username'], admin_doc['email'])
        flask_g.principal = admin
        user_doc = accounts.register_end_user(dict(USER, password=USER_PASSWORD))
        accounts.decide_account(user_doc['_id'], True, admin)
        user = Principal(user_doc['_id'], END_USER, user_doc['username'], user_doc['email'], user_doc['name'])
        flask_g.principal = user
        calibrations.upload_bundle(user, osp.basename(CALIBRATION_ZIP), calibration_zip)

        flask_g.principal = admin
        checkpoints.scan()
        active = None
        for doc in checkpoint_order(checkpoints.list_checkpoints()):
            print(f'checking {doc["fileName"]} ...', flush=True)
            try:
                active = checkpoints.select(doc['_id'], admin)
                break
            except AppError as e:
                reasons = '; '.join(p['reason'] for p in e.problems) if e.problems else ''
                print(f'  not usable: {e.message} {reasons}'.rstrip())
                if e.code == 'backend_unavailable':
                    break
        count = get_db(app).checkpoints.count_documents({})
    return active, count


# ------------------------------------------------------------------ serving
def free_port(port):
    for p in range(port, port + 20):
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1', p)) != 0:
                return p
    raise RuntimeError(f'no free port in {port}-{port + 19}')


def serve(app, port):
    from waitress import create_server
    sockets = {}
    server = create_server(app, map=sockets, host='0.0.0.0', port=port, threads=8, ident='retrack')
    thread = threading.Thread(target=server.run, name='retrack-web', daemon=True)
    thread.start()
    return server, sockets, thread


def start_cloudflared(port):
    """Cloudflare quick tunnel: a public https://<random>.trycloudflare.com link without an account."""
    if not osp.exists(CLOUDFLARED):
        sh(f'curl -fsSL -o {CLOUDFLARED} {CLOUDFLARED_URL} && chmod +x {CLOUDFLARED}')
    log_path = osp.join(WORK, 'cloudflared.log')
    log = open(log_path, 'w')
    proc = subprocess.Popen([CLOUDFLARED, 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{port}'],
                            stdout=log, stderr=subprocess.STDOUT)
    end = time.time() + 60
    while time.time() < end and proc.poll() is None:
        m = re.search(r'https://[-a-z0-9]+\.trycloudflare\.com', open(log_path).read())
        if m:
            return proc, m.group(0)
        time.sleep(0.5)
    print(f'The Cloudflare tunnel did not start; see {log_path}. Use the Colab link instead.')
    if proc.poll() is None:
        proc.terminate()
    return None, None


def colab_link(port):
    if not in_colab():
        return None
    try:
        from google.colab.output import eval_js
        return eval_js(f'google.colab.kernel.proxyPort({port}, {{"cache": false}})')
    except Exception as e:  # noqa: BLE001
        print(f'Colab link unavailable ({e})')
        return None


# ------------------------------------------------------------------ main
mount_drive()
sh(f'git -C {REPO} log --oneline -1')
wildtrack = ensure_dataset('wildtrack', DATA_ROOT)
pip_install()
sh(f'{sys.executable} -m pip install -q ' + ' '.join(f'"{p}"' for p in WEB_PACKAGES))
sh('nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no GPU: inference runs on the CPU and is slow '
   '(Runtime > Change runtime type > T4 GPU)"')

os.makedirs(WORK, exist_ok=True)
with open(SOURCES_FILE, 'w') as f:
    json.dump(recorded_sources(wildtrack), f, indent=1)
found = find_checkpoints()
link_checkpoints(found)
print(f'{len(found)} WILDTRACK checkpoint(s) found in: {", ".join(checkpoint_roots()) or "(no folders)"}')

app = build_app()
calibration = calibration_bundle(wildtrack)
with open(CALIBRATION_ZIP, 'wb') as f:
    f.write(calibration)
active, n_ckpt = seed(app, calibration)
port = free_port(PORT)
server, sockets, server_thread = serve(app, port)
_RETRACK_WEB.update(app=app, server=server, sockets=sockets)
tunnel, public_url = start_cloudflared(port) if TUNNEL == 'cloudflare' else (None, None)
_RETRACK_WEB['tunnel'] = tunnel
local_url = colab_link(port)

print('\n' + '=' * 100)
print('Retrack web app is running (in-memory database: everything is lost when this cell stops).\n')
if public_url:
    print(f'  Public link:  {public_url}')
if local_url:
    print(f'  Colab link:   {local_url}   (opens only in your browser while you are signed in to Colab)')
if not public_url and not local_url:
    print(f'  Local link:   http://127.0.0.1:{port}')
print(f'\n  Admin:     {ADMIN["email"]}  /  {ADMIN_PASSWORD}')
print(f'  End User:  {USER["email"]}  /  {USER_PASSWORD}   (approved; WILDTRACK calibration selected)')
if active:
    print(f'\n  Active checkpoint: {active["fileName"]} ({active.get("modelName")}, {active.get("version")}). '
          f'{n_ckpt} checkpoint(s) listed; the Admin can switch under Model checkpoints.')
else:
    print(f'\n  NO ACTIVE CHECKPOINT: {n_ckpt} checkpoint file(s) found, none usable (see above). Train one with '
          'colab/train_eval.py, or put a WILDTRACK last.ckpt in MyDrive/checkpoints/ and run this cell again.')
print('\n  To watch the model: sign in as the End User > Session setup > choose a WILDTRACK recording > Start.')
print('  New End Users can also register; the Admin approves them, and they can select the stored calibration.')
print('=' * 100, flush=True)

if BLOCK:
    try:
        while server_thread.is_alive():
            if tunnel is not None and tunnel.poll() is not None:
                print('The Cloudflare tunnel stopped; the Colab link still works.', flush=True)
                tunnel = None
            time.sleep(2)
    except KeyboardInterrupt:
        print('Stopping the web app ...', flush=True)
        shutdown(_RETRACK_WEB)
        print('Stopped.')
