from flask import Flask, session, request, jsonify, render_template
from limma.llm import config, chat, reset_chat
import os

app = Flask(__name__)
# Use a strong secret key in production (e.g., from environment variable)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

# Provider definitions (copied from the original console app)
PROVIDERS = {
    "1": {"name": "OpenAI", "models": ["gpt-5", "gpt-3.5-turbo"]},
    "2": {"name": "Gemini", "models": ["gemini-2.5-flash", "gemini-3-flash-preview"]},
    "3": {"name": "Groq", "models": ["llama-3.3-70b-versatile", "moonshotai/kimi-k2-instruct-0905"]},
    "4": {"name": "Mistral", "models": ["mistral-large-latest", "mistral-medium"]}
}

@app.route('/')
def index():
    """Serve the main chat interface."""
    return render_template('index.html')

@app.route('/api/providers', methods=['GET'])
def get_providers():
    """Return the list of available providers and their models."""
    return jsonify(PROVIDERS)

@app.route('/api/configure', methods=['POST'])
def configure():
    """
    Configure the LLM provider.
    Expects JSON: { "provider_key": "1", "model": "gpt-4", "api_key": "sk-..." }
    """
    data = request.get_json()
    provider_key = data.get('provider_key')
    model = data.get('model')
    api_key = data.get('api_key')

    if provider_key not in PROVIDERS:
        return jsonify({'error': 'Invalid provider'}), 400

    provider_info = PROVIDERS[provider_key]
    provider_name = provider_info['name'].lower()

    try:
        # Configure the global limma.llm settings
        config(provider=provider_name, api_key=api_key, model=model)
        # Store configuration in session for display purposes
        session['current_provider'] = provider_info['name']
        session['current_model'] = model
        # Initialize conversation history if it doesn't exist
        if 'conversation' not in session:
            session['conversation'] = []
        return jsonify({'success': True, 'provider': provider_info['name'], 'model': model})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat_endpoint():
    """
    Send a user message and get the AI response.
    Expects JSON: { "message": "Hello" }
    Returns the AI response and the updated conversation history.
    """
    if 'current_provider' not in session:
        return jsonify({'error': 'Please configure a provider first'}), 400

    data = request.get_json()
    user_message = data.get('message')
    if not user_message:
        return jsonify({'error': 'Message is required'}), 400

    # Append user message to session conversation
    if 'conversation' not in session:
        session['conversation'] = []
    session['conversation'].append({'role': 'user', 'content': user_message})
    session.modified = True

    try:
        # Call the underlying chat function
        ai_response = chat(user_message)
        # Append AI response
        session['conversation'].append({'role': 'assistant', 'content': ai_response})
        session.modified = True
        return jsonify({
            'response': ai_response,
            'history': session['conversation']
        })
    except Exception as e:
        # In case of error, we keep the user message but return the error
        return jsonify({'error': str(e)}), 500

@app.route('/api/reset', methods=['POST'])
def reset():
    """Clear the conversation and reset the underlying chat state."""
    try:
        reset_chat()
        session['conversation'] = []
        session.modified = True
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Return the current conversation history."""
    return jsonify(session.get('conversation', []))

if __name__ == '__main__':
    app.run(debug=True)
