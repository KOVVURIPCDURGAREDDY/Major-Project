"""backend/routes/predict_routes.py"""

from flask import Blueprint, request, jsonify
from backend.state import get_state
from backend.model.predict import predict_next_word
from backend.personalization.finetune import load_personal_model

predict_bp = Blueprint('predict', __name__)


@predict_bp.route('/api/predict', methods=['POST'])
def predict():
    state = get_state()
    if not state['loaded']:
        return jsonify({'error': 'Model not trained yet. POST /api/train first.'}), 503

    data    = request.get_json(force=True)
    words   = data.get('words', [])
    top_k   = int(data.get('top_k', 5))
    client  = data.get('client_id')   # optional: use personalized model

    if not words or len(words) < 1:
        return jsonify({'error': 'Provide at least 1 word in "words" list.'}), 400

    model = state['model']
    used_personal = False
    if client is not None:
        try:
            personal = load_personal_model(int(client))
            model = personal
            used_personal = True
        except (FileNotFoundError, ValueError):
            pass   # fall back to global model silently
        except Exception:
            pass   # fall back to global model silently

    preds = predict_next_word(
        model, state['vocab'], words,
        top_k=top_k,
        bigram_idx=state['bigram_idx'],
        trigram_idx=state['trigram_idx'],
    )

    return jsonify({
        'context'    : words,
        'predictions': [{'word': w, 'probability': p} for w, p in preds],
        'model_type' : 'personalized' if used_personal else 'global',
    })
