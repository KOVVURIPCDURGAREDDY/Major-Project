"""backend/routes/audit_routes.py"""

import threading
from flask import Blueprint, jsonify
from backend.state import get_state
from backend.privacy.audit import run_full_audit
from backend.model.train import NUM_ROUNDS

audit_bp = Blueprint('audit', __name__)

_status = {'running': False, 'result': None, 'error': None}


def _audit_thread():
    _status['running'] = True
    _status['error']   = None
    state = get_state()
    try:
        _status['result'] = run_full_audit(
            state['model'], state['vocab'], NUM_ROUNDS)
    except Exception as e:
        _status['error'] = str(e)
    finally:
        _status['running'] = False


@audit_bp.route('/api/audit', methods=['POST'])
def start_audit():
    state = get_state()
    if not state['loaded']:
        return jsonify({'error': 'Model not trained yet.'}), 503
    if _status['running']:
        return jsonify({'status': 'already_running'}), 409

    t = threading.Thread(target=_audit_thread, daemon=True)
    t.start()
    return jsonify({'status': 'started',
                    'message': 'Privacy audit started in background.'})


@audit_bp.route('/api/audit/result', methods=['GET'])
def audit_result():
    return jsonify({
        'running': _status['running'],
        'error'  : _status['error'],
        'result' : _status['result'],
    })
