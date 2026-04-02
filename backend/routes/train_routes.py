"""backend/routes/train_routes.py"""

import threading
from flask import Blueprint, jsonify
from backend.state import get_state, set_model, get_config
from backend.model.train import run_federated_training, MODEL_SAVE_PATH
import os

train_bp = Blueprint('train', __name__)

_training_status = {'running': False, 'progress': [], 'error': None}


def _train_thread():
    _training_status['running']  = True
    _training_status['progress'] = []
    _training_status['error']    = None

    def on_progress(rnd, total, loss, acc):
        _training_status['progress'].append(
            {'round': rnd, 'total': total,
             'loss': round(loss, 4), 'acc': round(acc, 4)})

    try:
        result = run_federated_training(progress_callback=on_progress)
        set_model(result['model'], result['history'])
    except Exception as e:
        _training_status['error'] = str(e)
    finally:
        _training_status['running'] = False


@train_bp.route('/api/train', methods=['POST'])
def start_training():
    if _training_status['running']:
        return jsonify({'status': 'already_running',
                        'message': 'Training is already in progress.'}), 409

    t = threading.Thread(target=_train_thread, daemon=True)
    t.start()
    return jsonify({'status': 'started',
                    'message': 'Federated training started in background.'})


@train_bp.route('/api/train/status', methods=['GET'])
def training_status():
    state    = get_state()
    progress = _training_status['progress']
    # If training finished this session, use history length for rounds_done
    history  = state.get('train_history', [])
    rounds_done = len(progress) if _training_status['running'] else (
        len(history) if history else len(progress)
    )
    return jsonify({
        'running'      : _training_status['running'],
        'error'        : _training_status['error'],
        'model_loaded' : state['loaded'],
        'rounds_done'  : rounds_done,
        'latest'       : progress[-1] if progress else (history[-1] if history else None),
        'model_exists' : os.path.exists(MODEL_SAVE_PATH),
    })


@train_bp.route('/api/config', methods=['GET'])
def get_model_config():
    state = get_state()
    cfg   = get_config()
    if state['loaded']:
        cfg['vocab_size']   = len(state['vocab'])
        cfg['total_params'] = int(state['model'].count_params())
    return jsonify(cfg)
