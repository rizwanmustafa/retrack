"""JSON endpoints: live tracking results (FR-22) and session commands. (The LIVE ingest endpoint for the camera
rig is switched off for now; sessions replay recorded sources.)"""
from flask import Blueprint, current_app, g, jsonify, request

from ..db import get_db
from ..errors import AppError
from ..security import END_USER, login_required
from ..timeutil import iso

bp = Blueprint('api', __name__, url_prefix='/api')


def _engine():
    return current_app.extensions['retrack_engine']


@bp.route('/sessions/<session_id>/live')
@login_required(END_USER)
def live_result(session_id):
    return jsonify(_engine().snapshot(session_id, g.principal, include_images=request.args.get('images') == '1'))


@bp.route('/sessions/<session_id>/stop', methods=['POST'])
@login_required(END_USER)
def stop(session_id):
    session = _engine().stop(session_id, g.principal)
    return jsonify({'sessionId': session_id, 'status': session['status'], 'runtimeStatus': session['runtimeStatus'],
                    'stopRequested': True}), 202


@bp.route('/sessions/<session_id>/status')
@login_required(END_USER)
def status(session_id):
    session = get_db().sessions.find_one({'_id': session_id, 'userId': g.principal.id})
    if session is None:
        raise AppError('This session does not exist or you may not access it.', status=404, code='not_found')
    return jsonify({'sessionId': session_id, 'status': session['status'], 'runtimeStatus': session['runtimeStatus'],
                    'framesProcessed': session['framesProcessed'], 'endTime': iso(session['endTime'])})

