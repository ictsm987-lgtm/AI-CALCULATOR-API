Universal Solver - single-file Python app
Features:
- Math: symbolic evaluation, simplify, solve equations, derivatives, integrals, linear systems
- Physics: unit-aware calculations using pint; common formulas (kinematics, energy, force)
- Chemistry: molar mass from formula, moles↔mass, simple stoichiometry helper
- Exposes both a CLI and a minimal Flask web API for quick testing

Run:
    pip install sympy numpy pint flask
    python universal_solver.py       # starts Flask server on http://127.0.0.1:5000
    OR
    python universal_solver.py --cli

Note: This is a high-level starter. It aims to handle many problems but isn't a full CAS/chemistry engine.
"""

from flask import Flask, request, jsonify
import argparse
import re
import math
from fractions import Fraction

# Math tools
import sympy as sp
import numpy as np

# Units
from pint import UnitRegistry
ureg = UnitRegistry()
Q_ = ureg.Quantity

app = Flask(__name__)

# --- Chemistry: simple atomic weights (common elements) ---
ATOMIC_WEIGHTS = {
    'H': 1.00794, 'He': 4.002602, 'Li': 6.941, 'Be': 9.012182,
    'B': 10.811, 'C': 12.0107, 'N': 14.0067, 'O': 15.9994,
    'F': 18.9984032, 'Ne': 20.1797, 'Na': 22.98976928, 'Mg': 24.3050,
    'Al': 26.9815386, 'Si': 28.0855, 'P': 30.973762, 'S': 32.065,
    'Cl': 35.453, 'Ar': 39.948, 'K': 39.0983, 'Ca': 40.078,
    'Sc': 44.955912, 'Ti': 47.867, 'V': 50.9415, 'Cr': 51.9961,
    'Mn': 54.938045, 'Fe': 55.845, 'Co': 58.933195, 'Ni': 58.6934,
    'Cu': 63.546, 'Zn': 65.38, 'Ga': 69.723, 'Ge': 72.64,
    'As': 74.92160, 'Se': 78.96, 'Br': 79.904, 'Kr': 83.798,
    'Rb': 85.4678, 'Sr': 87.62, 'Y': 88.90585, 'Zr': 91.224,
    'Nb': 92.90638, 'Mo': 95.96, 'Tc': 98.0, 'Ru': 101.07,
    'Rh': 102.90550, 'Pd': 106.42, 'Ag': 107.8682, 'Cd': 112.411,
    'In': 114.818, 'Sn': 118.710, 'Sb': 121.760, 'I': 126.90447,
    'Te': 127.60, 'Xe': 131.293, 'Cs': 132.9054519, 'Ba': 137.327,
    'La': 138.90547, 'Ce': 140.116, 'Pr': 140.90765, 'Nd': 144.242,
    'Pm': 145.0, 'Sm': 150.36, 'Eu': 151.964, 'Gd': 157.25,
    'Tb': 158.92535, 'Dy': 162.500, 'Ho': 164.93032, 'Er': 167.259,
    'Tm': 168.93421, 'Yb': 173.054, 'Lu': 174.9668, 'Hf': 178.49,
    'Ta': 180.94788, 'W': 183.84, 'Re': 186.207, 'Os': 190.23,
    'Ir': 192.217, 'Pt': 195.084, 'Au': 196.966569, 'Hg': 200.59,
    'Tl': 204.3833, 'Pb': 207.2, 'Bi': 208.98040, 'Po': 209.0,
    'At': 210.0, 'Rn': 222.0, 'Fr': 223.0, 'Ra': 226.0,
    'Ac': 227.0, 'Th': 232.0377, 'Pa': 231.03588, 'U': 238.02891
}

ELEMENT_RE = re.compile(r'([A-Z][a-z]?)(\d*)')


def molar_mass(formula: str) -> float:
    """Compute molar mass (g/mol) from a simple chemical formula like 'C6H12O6' or 'H2O'."""
    formula = formula.replace(' ', '')
    parts = ELEMENT_RE.findall(formula)
    if not parts:
        raise ValueError('Could not parse formula')
    total = 0.0
    for (elem, num) in parts:
        if elem not in ATOMIC_WEIGHTS:
            raise ValueError(f'Unknown element: {elem}')
        count = int(num) if num else 1
        total += ATOMIC_WEIGHTS[elem] * count
    return total


def moles_from_mass(mass_g: float, formula: str) -> float:
    mm = molar_mass(formula)
    return mass_g / mm


def mass_from_moles(moles: float, formula: str) -> float:
    mm = molar_mass(formula)
    return moles * mm

# --- Math helpers using sympy ---

def solve_equation(eq_str: str, symbol_str: str = 'x'):
    x = sp.symbols(symbol_str)
    # Accept formats like '2*x+3=7' or 'sin(x)-0.5=0'
    if '=' in eq_str:
        left, right = eq_str.split('=', 1)
        expr = sp.Eq(sp.sympify(left), sp.sympify(right))
    else:
        expr = sp.Eq(sp.sympify(eq_str), 0)
    sol = sp.solve(expr, x)
    return sol


def differentiate(expr: str, var: str = 'x'):
    v = sp.symbols(var)
    return sp.diff(sp.sympify(expr), v)


def integrate(expr: str, var: str = 'x'):
    v = sp.symbols(var)
    return sp.integrate(sp.sympify(expr), v)


def evaluate_expression(expr: str, subs: dict = None):
    e = sp.sympify(expr)
    if subs:
        return float(e.subs(subs))
    else:
        return float(e.evalf())

# --- Physics helpers ---

def kinematics_displacement(u=None, v=None, a=None, t=None):
    # Use v = u + a t; s = u t + 0.5 a t^2; v^2 = u^2 + 2 a s
    # Solve for missing variable among u, v, a, t, return dict
    # This function does numeric solving for simple missing value
    vals = {'u': u, 'v': v, 'a': a, 't': t}
    # If s is requested, user can compute with known u,a,t
    if vals['t'] is not None and vals['u'] is not None and vals['a'] is not None:
        s = vals['u'] * vals['t'] + 0.5 * vals['a'] * (vals['t'] ** 2)
        return {'s': s}
    # If v missing and u,a,t present
    if vals['v'] is None and vals['u'] is not None and vals['a'] is not None and vals['t'] is not None:
        vals['v'] = vals['u'] + vals['a'] * vals['t']
        return {'v': vals['v']}
    # If u missing and v,a,t present
    if vals['u'] is None and vals['v'] is not None and vals['a'] is not None and vals['t'] is not None:
        vals['u'] = vals['v'] - vals['a'] * vals['t']
        return {'u': vals['u']}
    # If a missing and v,u,t present
    if vals['a'] is None and vals['v'] is not None and vals['u'] is not None and vals['t'] is not None:
        vals['a'] = (vals['v'] - vals['u']) / vals['t']
        return {'a': vals['a']}
    # If t missing and v,u,a present
    if vals['t'] is None and vals['v'] is not None and vals['u'] is not None and vals['a'] is not None:
        vals['t'] = (vals['v'] - vals['u']) / vals['a']
        return {'t': vals['t']}
    # If s requested and we have v and u and a not known: use v^2 = u^2 + 2 a s
    raise ValueError('Insufficient or unsupported combination for kinematics_displacement')


def energy_kinetic(mass, vel):
    return 0.5 * mass * (vel ** 2)


def potential_energy(mass, height, g=9.80665):
    return mass * g * height

# Unit-aware calculator using pint

def unit_calc(formula: str):
    # Evaluate a formula with units, e.g. '10 * meter / second ** 2'
    # For safety only allow certain names
    allowed_names = {'sin': math.sin, 'cos': math.cos, 'tan': math.tan, 'sqrt': math.sqrt}
    u = ureg
    # Provide units in locals
    local_vars = {k: getattr(u, k) for k in dir(u) if not k.startswith('_') and k.islower()}
    local_vars.update(allowed_names)
    try:
        res = eval(formula, {'__builtins__': {}}, local_vars)
    except Exception as e:
        raise ValueError(f'Error in unit calc: {e}')
    return res

# --- Flask API endpoints ---

@app.route('/math/evaluate', methods=['POST'])
def api_math_evaluate():
    data = request.json or {}
    expr = data.get('expr')
    if not expr:
        return jsonify({'error': 'expr missing'}), 400
    try:
        res = evaluate_expression(expr)
        return jsonify({'result': res})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/math/solve', methods=['POST'])
def api_math_solve():
    data = request.json or {}
    eq = data.get('equation')
    symbol = data.get('symbol', 'x')
    if not eq:
        return jsonify({'error': 'equation missing'}), 400
    try:
        sol = solve_equation(eq, symbol)
        return jsonify({'solution': [str(s) for s in sol]})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/math/differentiate', methods=['POST'])
def api_diff():
    data = request.json or {}
    expr = data.get('expr')
    var = data.get('var', 'x')
    if not expr:
        return jsonify({'error': 'expr missing'}), 400
    try:
        res = differentiate(expr, var)
        return jsonify({'derivative': str(res)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/math/integrate', methods=['POST'])
def api_int():
    data = request.json or {}
    expr = data.get('expr')
    var = data.get('var', 'x')
    if not expr:
        return jsonify({'error': 'expr missing'}), 400
    try:
        res = integrate(expr, var)
        return jsonify({'integral': str(res)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/chem/molar_mass', methods=['POST'])
def api_molar_mass():
    data = request.json or {}
    formula = data.get('formula')
    if not formula:
        return jsonify({'error': 'formula missing'}), 400
    try:
        mm = molar_mass(formula)
        return jsonify({'molar_mass_g_per_mol': mm})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/chem/moles_from_mass', methods=['POST'])
def api_moles_from_mass():
    data = request.json or {}
    formula = data.get('formula')
    mass = data.get('mass_g')
    if formula is None or mass is None:
        return jsonify({'error': 'formula or mass_g missing'}), 400
    try:
        n = moles_from_mass(float(mass), formula)
        return jsonify({'moles': n})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/physics/kinematics', methods=['POST'])
def api_kinematics():
    data = request.json or {}
    # Accept u,v,a,t (floats). Returns whatever it can compute.
    try:
        res = kinematics_displacement(
            u=data.get('u'), v=data.get('v'), a=data.get('a'), t=data.get('t')
        )
        return jsonify(res)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/units/eval', methods=['POST'])
def api_unit_eval():
    data = request.json or {}
    expr = data.get('expr')
    if not expr:
        return jsonify({'error': 'expr missing'}), 400
    try:
        res = unit_calc(expr)
        # Convert to string for JSON
        return jsonify({'result': str(res)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# --- CLI helpers ---

def cli_loop():
    print('Universal Solver CLI - type "help" for commands, "exit" to quit')
    while True:
        cmd = input('> ').strip()
        if cmd in ('exit', 'quit'):
            break
        if cmd == 'help':
            print('Commands:\n  math: <expr>\n  solve: <equation>\n  diff: <expr>\n  int: <expr>\n  molmass: <formula>\n  moles: <mass_g> <formula>\n  units: <expr with units>')
            continue
        if cmd.startswith('math:'):
            expr = cmd[len('math:'):].strip()
            try:
                print(evaluate_expression(expr))
            except Exception as e:
                print('Error:', e)
            continue
        if cmd.startswith('solve:'):
            eq = cmd[len('solve:'):].strip()
            try:
                print(solve_equation(eq))
            except Exception as e:
                print('Error:', e)
            continue
        if cmd.startswith('diff:'):
            expr = cmd[len('diff:'):].strip()
            try:
                print(differentiate(expr))
            except Exception as e:
                print('Error:', e)
            continue
        if cmd.startswith('int:'):
            expr = cmd[len('int:'):].strip()
            try:
                print(integrate(expr))
            except Exception as e:
                print('Error:', e)
            continue
        if cmd.startswith('molmass:'):
            formula = cmd[len('molmass:'):].strip()
            try:
                print('Molar mass (g/mol):', molar_mass(formula))
            except Exception as e:
                print('Error:', e)
            continue
        if cmd.startswith('moles:'):
            rest = cmd[len('moles:'):].strip().split()
            if len(rest) < 2:
                print('Usage: moles: <mass_g> <formula>')
                continue
            mass = float(rest[0]); formula = rest[1]
            try:
                print('Moles:', moles_from_mass(mass, formula))
            except Exception as e:
                print('Error:', e)
            continue
        if cmd.startswith('units:'):
            expr = cmd[len('units:'):].strip()
            try:
                print(unit_calc(expr))
            except Exception as e:
                print('Error:', e)
            continue
        print('Unknown command. Type "help".')

# --- Entry point ---

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cli', action='store_true', help='Run CLI instead of web server')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()
    if args.cli:
        cli_loop()
    else:
        print(f'Starting server on http://{args.host}:{args.port}')
        app.run(host=args.host, port=args.port)


{"updates":[{"pattern":"(?s).","multiple":false,"replacement":"# Universal Solver\n\nThis document contains everything needed to run the Universal Solver backend (Python) and a React Native (Expo) Android app frontend (single-textbox stylish UI) that talks to the backend online. Use this as a ready-to-build project — both server and mobile app code included.\n\n---\n\n## 1) Backend: universal_solver.py\n\n(Paste of the complete Python backend file — same code as previously created.)\n\n```python\n# --- BEGIN universal_solver.py ---\n"""\nUniversal Solver - single-file Python app\nFeatures:\n- Math: symbolic evaluation, simplify, solve equations, derivatives, integrals, linear systems\n- Physics: unit-aware calculations using pint; common formulas (kinematics, energy, force)\n- Chemistry: molar mass from formula, moles↔mass, simple stoichiometry helper\n- Exposes both a CLI and a minimal Flask web API for quick testing\n\nRun:\n    pip install sympy numpy pint flask\n    python universal_solver.py       # starts Flask server on http://127.0.0.1:5000\n    OR\n    python universal_solver.py --cli\n\nNote: This is a high-level starter. It aims to handle many problems but isn't a full CAS/chemistry engine.\n"""\n\nfrom flask import Flask, request, jsonify\nimport argparse\nimport re\nimport math\nfrom fractions import Fraction\n\n# Math tools\nimport sympy as sp\nimport numpy as np\n\n# Units\nfrom pint import UnitRegistry\nureg = UnitRegistry()\nQ_ = ureg.Quantity\n\napp = Flask(name)\n\n# --- Chemistry: simple atomic weights (common elements) ---\nATOMIC_WEIGHTS = {\n    'H': 1.00794, 'He': 4.002602, 'Li': 6.941, 'Be': 9.012182,\n    'B': 10.811, 'C': 12.0107, 'N': 14.0067, 'O': 15.9994,\n    'F': 18.9984032, 'Ne': 20.1797, 'Na': 22.98976928, 'Mg': 24.3050,\n    'Al': 26.9815386, 'Si': 28.0855, 'P': 30.973762, 'S': 32.065,\n    'Cl': 35.453, 'Ar': 39.948, 'K': 39.0983, 'Ca': 40.078,\n    'Sc': 44.955912, 'Ti': 47.867, 'V': 50.9415, 'Cr': 51.9961,\n    'Mn': 54.938045, 'Fe': 55.845, 'Co': 58.933195, 'Ni': 58.6934,\n    'Cu': 63.546, 'Zn': 65.38, 'Ga': 69.723, 'Ge': 72.64,\n    'As': 74.92160, 'Se': 78.96, 'Br': 79.904, 'Kr': 83.798,\n    'Rb': 85.4678, 'Sr': 87.62, 'Y': 88.90585, 'Zr': 91.224,\n    'Nb': 92.90638, 'Mo': 95.96, 'Tc': 98.0, 'Ru': 101.07,\n    'Rh': 102.90550, 'Pd': 106.42, 'Ag': 107.8682, 'Cd': 112.411,\n    'In': 114.818, 'Sn': 118.710, 'Sb': 121.760, 'I': 126.90447,\n    'Te': 127.60, 'Xe': 131.293, 'Cs': 132.9054519, 'Ba': 137.327,\n    'La': 138.90547, 'Ce': 140.116, 'Pr': 140.90765, 'Nd': 144.242,\n    'Pm': 145.0, 'Sm': 150.36, 'Eu': 151.964, 'Gd': 157.25,\n    'Tb': 158.92535, 'Dy': 162.500, 'Ho': 164.93032, 'Er': 167.259,\n    'Tm': 168.93421, 'Yb': 173.054, 'Lu': 174.9668, 'Hf': 178.49,\n    'Ta': 180.94788, 'W': 183.84, 'Re': 186.207, 'Os': 190.23,\n    'Ir': 192.217, 'Pt': 195.084, 'Au': 196.966569, 'Hg': 200.59,\n    'Tl': 204.3833, 'Pb': 207.2, 'Bi': 208.98040, 'Po': 209.0,\n    'At': 210.0, 'Rn': 222.0, 'Fr': 223.0, 'Ra': 226.0,\n    'Ac': 227.0, 'Th': 232.0377, 'Pa': 231.03588, 'U': 238.02891\n}\n\nELEMENT_RE = re.compile(r'([A-Z][a-z]?)(\d)')\n\n\ndef molar_mass(formula: str) -> float:\n    """Compute molar mass (g/mol) from a simple chemical formula like 'C6H12O6' or 'H2O'."""\n    formula = formula.replace(' ', '')\n    parts = ELEMENT_RE.findall(formula)\n    if not parts:\n        raise ValueError('Could not parse formula')\n    total = 0.0\n    for (elem, num) in parts:\n        if elem not in ATOMIC_WEIGHTS:\n            raise ValueError(f'Unknown element: {elem}')\n        count = int(num) if num else 1\n        total += ATOMIC_WEIGHTS[elem] * count\n    return total\n\n\ndef moles_from_mass(mass_g: float, formula: str) -> float:\n    mm = molar_mass(formula)\n    return mass_g / mm\n\n\ndef mass_from_moles(moles: float, formula: str) -> float:\n    mm = molar_mass(formula)\n    return moles * mm\n\n# --- Math helpers using sympy ---\n\ndef solve_equation(eq_str: str, symbol_str: str = 'x'):\n    x = sp.symbols(symbol_str)\n    # Accept formats like '2*x+3=7' or 'sin(x)-0.5=0'\n    if '=' in eq_str:\n        left, right = eq_str.split('=', 1)\n        expr = sp.Eq(sp.sympify(left), sp.sympify(right))\n    else:\n        expr = sp.Eq(sp.sympify(eq_str), 0)\n    sol = sp.solve(expr, x)\n    return sol\n\n\ndef differentiate(expr: str, var: str = 'x'):\n    v = sp.symbols(var)\n    return sp.diff(sp.sympify(expr), v)\n\n\ndef integrate(expr: str, var: str = 'x'):\n    v = sp.symbols(var)\n    return sp.integrate(sp.sympify(expr), v)\n\n\ndef evaluate_expression(expr: str, subs: dict = None):\n    e = sp.sympify(expr)\n    if subs:\n        return float(e.subs(subs))\n    else:\n        return float(e.evalf())\n\n# --- Physics helpers ---\n\ndef kinematics_displacement(u=None, v=None, a=None, t=None):\n    # Use v = u + a t; s = u t + 0.5 a t^2; v^2 = u^2 + 2 a s\n    # Solve for missing variable among u, v, a, t, return dict\n    # This function does numeric solving for simple missing value\n    vals = {'u': u, 'v': v, 'a': a, 't': t}\n    # If s is requested, user can compute with known u,a,t\n    if vals['t'] is not None and vals['u'] is not None and vals['a'] is not None:\n        s = vals['u'] * vals['t'] + 0.5 * vals['a'] * (vals['t'] ** 2)\n        return {'s': s}\n    # If v missing and u,a,t present\n    if vals['v'] is None and vals['u'] is not None and vals['a'] is not None and vals['t'] is not None:\n        vals['v'] = vals['u'] + vals['a'] * vals['t']\n        return {'v': vals['v']}\n    # If u missing and v,a,t present\n    if vals['u'] is None and vals['v'] is not None and vals['a'] is not None and vals['t'] is not None:\n        vals['u'] = vals['v'] - vals['a'] * vals['t']\n        return {'u': vals['u']}\n    # If a missing and v,u,t present\n    if vals['a'] is None and vals['v'] is not None and vals['u'] is not None and vals['t'] is not None:\n        vals['a'] = (vals['v'] - vals['u']) / vals['t']\n        return {'a': vals['a']}\n    # If t missing and v,u,a present\n    if vals['t'] is None and vals['v'] is not None and vals['u'] is not None and vals['a'] is not None:\n        vals['t'] = (vals['v'] - vals['u']) / vals['a']\n        return {'t': vals['t']}\n    # If s requested and we have v and u and a not known: use v^2 = u^2 + 2 a s\n    raise ValueError('Insufficient or unsupported combination for kinematics_displacement')\n\n\ndef energy_kinetic(mass, vel):\n    return 0.5 * mass * (vel ** 2)\n\n\ndef potential_energy(mass, height, g=9.80665):\n    return mass * g * height\n\n# Unit-aware calculator using pint\n\ndef unit_calc(formula: str):\n    # Evaluate a formula with units, e.g. '10 * meter / second ** 2'\n    # For safety only allow certain names\n    allowed_names = {'sin': math.sin, 'cos': math.cos, 'tan': math.tan, 'sqrt': math.sqrt}\n    u = ureg\n    # Provide units in locals\n    local_vars = {k: getattr(u, k) for k in dir(u) if not k.startswith('_') and k.islower()}\n    local_vars.update(allowed_names)\n    try:\n        res = eval(formula, {'builtins': {}}, local_vars)\n    except Exception as e:\n        raise ValueError(f'Error in unit calc: {e}')\n    return res\n\n# --- Flask API endpoints ---\n\n@app.route('/math/evaluate', methods=['POST'])\ndef api_math_evaluate():\n    data = request.json or {}\n    expr = data.get('expr')\n    if not expr:\n        return jsonify({'error': 'expr missing'}), 400\n    try:\n        res


