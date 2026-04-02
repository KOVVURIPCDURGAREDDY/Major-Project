"""backend/routes/personalize_routes.py"""

import threading
from flask import Blueprint, request, jsonify
from backend.state import get_state
from backend.personalization.finetune import run_all_personalization
from backend.data.client_data import CLIENT_PERSONAS

personalize_bp = Blueprint('personalize', __name__)

_status = {'running': False, 'results': [], 'error': None}


def _personalize_thread(force_retrain: bool):
    _status['running'] = True
    _status['error']   = None
    state = get_state()
    try:
        results = run_all_personalization(
            state['model'], state['vocab'], force_retrain=force_retrain)
        _status['results'] = results
    except Exception as e:
        _status['error'] = str(e)
    finally:
        _status['running'] = False


@personalize_bp.route('/api/personalize', methods=['POST'])
def start_personalization():
    state = get_state()
    if not state['loaded']:
        return jsonify({'error': 'Model not trained yet.'}), 503
    if _status['running']:
        return jsonify({'status': 'already_running'}), 409

    force = request.get_json(force=True, silent=True) or {}
    t = threading.Thread(
        target=_personalize_thread,
        args=(bool(force.get('retrain', False)),),
        daemon=True,
    )
    t.start()
    return jsonify({'status': 'started',
                    'message': 'Personalization started in background.'})


@personalize_bp.route('/api/personalize/status', methods=['GET'])
def personalize_status():
    results_with_persona = []
    for r in _status['results']:
        cid = r.get('client_id', 0)
        persona = CLIENT_PERSONAS[cid - 1] if 1 <= cid <= len(CLIENT_PERSONAS) else 'Unknown'
        results_with_persona.append({**r, 'persona': persona})

    return jsonify({
        'running': _status['running'],
        'error'  : _status['error'],
        'results': results_with_persona,
    })
