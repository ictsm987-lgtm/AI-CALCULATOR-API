from flask import Flask, request, jsonify
import sympy as sp

app = Flask(__name__)

@app.route('/')
def home():
    return "AI Solver API is running!"

@app.route('/solve', methods=['POST'])
def solve():
    data = request.get_json()
    question = data.get('question', '').lower()

    try:
        # Simple math solver
        if any(op in question for op in ['+', '-', '*', '/', '=', '^']):
            expr = sp.sympify(question.replace('=', '-(') + ')') if '=' in question else sp.sympify(question)
            solution = sp.solve(expr)
            return jsonify({'answer': str(solution)})

        # Chemistry example
        elif "mole" in question or "mol" in question:
            return jsonify({'answer': "Use n = m/M (moles = mass / molar mass)"})

        # Physics example
        elif "force" in question:
            return jsonify({'answer': "F = m × a"})

        else:
            return jsonify({'answer': "Sorry, I couldn't understand that."})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)