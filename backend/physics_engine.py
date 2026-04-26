"""
Voltra Physics Engine
=====================
Ground-truth physics for FieldSurge synthetic data generation and result validation.
Three scenarios: fuse/breaker sizing, wire/cable sizing, dead circuit fault diagnosis.

Standards:
- Voltage: 230V AC, 50Hz (IEC)
- Wire: IEC 60228 cross-sections (mm²), copper conductors
- Breakers: IEC 60898 standard ratings
- Resistivity: copper at 20°C = 1.724e-8 Ω·m
"""

import numpy as np
from typing import Dict, List, Tuple

# =============================================================================
# CONSTANTS
# =============================================================================

COPPER_RESISTIVITY = 1.724e-8          # Ω·m at 20°C
TEMP_COEFFICIENT_COPPER = 0.00393      # per °C
STANDARD_TEMP = 20.0                   # °C reference

# IEC 60898 standard breaker/fuse ratings (Amperes)
IEC_BREAKER_RATINGS = [6, 10, 16, 20, 25, 32, 40, 50, 63, 80, 100, 125]

# IEC 60228 standard wire cross-sections (mm²) with current capacity (amperes)
# Current ratings: clipped/enclosed installation, ambient 30°C, copper
IEC_WIRE_TABLE = {
    1.0:  14,
    1.5:  18,
    2.5:  25,
    4.0:  34,
    6.0:  43,
    10.0: 60,
    16.0: 80,
    25.0: 101,
    35.0: 122,
    50.0: 153,
}

# Derating factors for installation type
INSTALLATION_DERATING = {
    'open_air':    1.00,   # Fully exposed, best cooling
    'conduit':     0.80,   # Inside conduit/trunking
    'enclosed':    0.70,   # Enclosed in wall/ceiling void
    'underground': 0.75,   # Direct buried
}

# Derating factors for ambient temperature (relative to 30°C baseline)
TEMP_DERATING = {
    25: 1.04,
    30: 1.00,
    35: 0.96,
    40: 0.91,
    45: 0.87,
    50: 0.82,
}

# Max allowable voltage drop % by circuit type (IEC recommendation)
MAX_VOLTAGE_DROP = {
    'lighting': 3.0,
    'power':    5.0,
    'motor':    5.0,
}

# =============================================================================
# SCENARIO 1: FUSE / BREAKER SIZING
# =============================================================================

class FuseSizing:
    """
    Physics for overcurrent protection sizing.
    
    Core equations:
        I_load = P / (V * pf)              — load current from wattage
        I_breaker >= I_load * safety_factor — minimum protection rating
        Nearest IEC standard rating selected above minimum
    """

    def evaluate(self, params: Dict) -> Dict:
        """
        Evaluate a fuse/breaker sizing scenario.

        Inputs (params):
            load_watts      : Total load power (W)
            voltage         : Supply voltage (V), default 230
            power_factor    : Load power factor, 0.6–1.0, default 0.95
            safety_factor   : Overcurrent headroom multiplier, default 1.25
            n_circuits      : Number of parallel circuits sharing the breaker, default 1

        Outputs:
            I_load_A        : Actual load current (A)
            I_minimum_A     : Minimum acceptable breaker rating (A)
            recommended_A   : Nearest IEC standard rating above minimum (A)
            next_up_A       : One step higher than recommended (A), for safety margin
            is_safe         : True if recommended rating is valid
            utilization_pct : Load as % of breaker rating (ideal: 70–80%)
            score           : Sizing quality score 0–100 (100 = perfectly sized)
            notes           : Human-readable explanation
        """
        load_watts   = params.get('load_watts', 1000)
        voltage      = params.get('voltage', 230)
        pf           = np.clip(params.get('power_factor', 0.95), 0.6, 1.0)
        safety       = np.clip(params.get('safety_factor', 1.25), 1.0, 2.0)
        n_circuits   = max(1, int(params.get('n_circuits', 1)))

        # Load current per circuit
        I_load = load_watts / (voltage * pf * n_circuits)

        # Minimum breaker rating
        I_minimum = I_load * safety

        # Select nearest IEC rating above minimum
        recommended = None
        next_up = None
        for i, rating in enumerate(IEC_BREAKER_RATINGS):
            if rating >= I_minimum:
                recommended = rating
                if i + 1 < len(IEC_BREAKER_RATINGS):
                    next_up = IEC_BREAKER_RATINGS[i + 1]
                else:
                    next_up = rating
                break

        if recommended is None:
            # Overload — exceeds standard range
            return {
                'I_load_A': round(I_load, 2),
                'I_minimum_A': round(I_minimum, 2),
                'recommended_A': None,
                'next_up_A': None,
                'is_safe': False,
                'utilization_pct': 100.0,
                'score': 0.0,
                'notes': 'Load exceeds standard IEC breaker range. Split into multiple circuits.'
            }

        utilization = (I_load / recommended) * 100

        # Score: penalise under-sizing (unsafe) and severe over-sizing (wasteful/slow trip)
        if utilization < 50:
            score = 60 - (50 - utilization)   # Over-sized
        elif utilization <= 80:
            score = 100                        # Ideal zone
        elif utilization <= 95:
            score = 80                         # Acceptable
        else:
            score = 40                         # Too close to limit

        score = float(np.clip(score, 0, 100))

        notes = (
            f"Load draws {I_load:.1f}A. "
            f"With {safety:.2f}x safety factor, minimum rating is {I_minimum:.1f}A. "
            f"Select {recommended}A breaker ({utilization:.0f}% utilization). "
            f"{'Ideal sizing.' if 60 <= utilization <= 80 else ''}"
            f"{'Consider {next_up}A for extra headroom.' if utilization > 80 and next_up else ''}"
        )

        return {
            'I_load_A':       round(I_load, 3),
            'I_minimum_A':    round(I_minimum, 3),
            'recommended_A':  recommended,
            'next_up_A':      next_up,
            'is_safe':        utilization <= 100,
            'utilization_pct': round(utilization, 1),
            'score':          score,
            'notes':          notes
        }

    def generate_dataset(self, n_samples: int = 2000) -> List[Dict]:
        """Generate synthetic training data across realistic parameter space."""
        rng = np.random.default_rng(42)
        dataset = []

        for _ in range(n_samples):
            params = {
                'load_watts':   rng.uniform(100, 15000),
                'voltage':      rng.choice([110, 220, 230, 240]),
                'power_factor': rng.uniform(0.6, 1.0),
                'safety_factor': rng.uniform(1.1, 1.5),
                'n_circuits':   int(rng.choice([1, 1, 1, 2, 3])),  # Weighted toward 1
            }
            result = self.evaluate(params)
            if result['is_safe'] and result['recommended_A'] is not None:
                dataset.append({**params, **result})

        return dataset


# =============================================================================
# SCENARIO 2: WIRE / CABLE SIZING
# =============================================================================

class WireSizing:
    """
    Physics for wire/cable cross-section selection.

    Core equations:
        I_load     = P / (V * pf)
        R_cable    = ρ * (2 * L) / A         — round trip resistance
        V_drop     = I_load * R_cable
        V_drop_pct = (V_drop / V) * 100
        P_loss     = I_load² * R_cable

    Wire must satisfy BOTH:
        1. Current capacity >= I_load (with derating)
        2. Voltage drop <= max allowed %
    """

    def _resistance(self, cross_section_mm2: float, length_m: float,
                    temp_c: float = 20.0) -> float:
        """Cable resistance (both conductors) in Ohms."""
        area_m2 = cross_section_mm2 * 1e-6
        R_20 = COPPER_RESISTIVITY * (2 * length_m) / area_m2
        # Temperature correction
        R_t = R_20 * (1 + TEMP_COEFFICIENT_COPPER * (temp_c - STANDARD_TEMP))
        return R_t

    def evaluate(self, params: Dict) -> Dict:
        """
        Evaluate a wire sizing scenario.

        Inputs (params):
            load_watts      : Total load power (W)
            voltage         : Supply voltage (V), default 230
            power_factor    : Load power factor, default 0.95
            cable_length_m  : One-way cable run length (m)
            installation    : 'open_air' | 'conduit' | 'enclosed' | 'underground'
            ambient_temp_c  : Ambient temperature (°C), default 30
            circuit_type    : 'lighting' | 'power' | 'motor' for voltage drop limit

        Outputs:
            I_load_A            : Load current (A)
            recommended_mm2     : Minimum sufficient IEC cross-section (mm²)
            v_drop_pct          : Voltage drop at recommended size (%)
            v_drop_v            : Voltage drop in volts
            power_loss_w        : Cable power loss (W)
            current_capacity_a  : Derated current capacity of recommended wire (A)
            utilization_pct     : Load current as % of wire capacity
            is_safe             : True if both current and voltage drop criteria met
            score               : Quality score 0–100
            notes               : Explanation
        """
        load_watts   = params.get('load_watts', 1000)
        voltage      = params.get('voltage', 230)
        pf           = np.clip(params.get('power_factor', 0.95), 0.6, 1.0)
        length_m     = max(1.0, params.get('cable_length_m', 20))
        installation = params.get('installation', 'conduit')
        ambient_temp = params.get('ambient_temp_c', 30)
        circuit_type = params.get('circuit_type', 'power')

        I_load = load_watts / (voltage * pf)
        max_vdrop = MAX_VOLTAGE_DROP.get(circuit_type, 5.0)

        # Derating factors
        install_factor = INSTALLATION_DERATING.get(installation, 0.80)
        temp_factor = TEMP_DERATING.get(
            min(TEMP_DERATING.keys(), key=lambda t: abs(t - ambient_temp)), 1.0
        )
        combined_derating = install_factor * temp_factor

        recommended_mm2 = None
        v_drop_pct = None
        v_drop_v = None
        power_loss = None
        capacity_derated = None

        for mm2, base_capacity in IEC_WIRE_TABLE.items():
            derated_capacity = base_capacity * combined_derating

            # Check current capacity
            if derated_capacity < I_load:
                continue

            # Check voltage drop
            R = self._resistance(mm2, length_m, ambient_temp)
            vdrop_v = I_load * R
            vdrop_pct = (vdrop_v / voltage) * 100

            if vdrop_pct <= max_vdrop:
                recommended_mm2 = mm2
                v_drop_pct = vdrop_pct
                v_drop_v = vdrop_v
                power_loss = (I_load ** 2) * R
                capacity_derated = derated_capacity
                break

        if recommended_mm2 is None:
            return {
                'I_load_A': round(I_load, 3),
                'recommended_mm2': None,
                'v_drop_pct': None,
                'v_drop_v': None,
                'power_loss_w': None,
                'current_capacity_a': None,
                'utilization_pct': None,
                'is_safe': False,
                'score': 0.0,
                'notes': 'No standard IEC wire can meet both current and voltage drop requirements for this run. Split circuit or increase supply voltage.'
            }

        utilization = (I_load / capacity_derated) * 100

        # Score: lower voltage drop + good utilization = better
        vdrop_score = max(0, 100 - (v_drop_pct / max_vdrop) * 50)
        util_score  = 100 if 50 <= utilization <= 85 else max(0, 100 - abs(utilization - 70))
        score = float((vdrop_score + util_score) / 2)

        notes = (
            f"Load draws {I_load:.1f}A over {length_m}m. "
            f"Derated capacity ({installation}, {ambient_temp}°C): {capacity_derated:.1f}A. "
            f"Voltage drop: {v_drop_v:.2f}V ({v_drop_pct:.2f}%) — limit is {max_vdrop}%. "
            f"Power lost in cable: {power_loss:.1f}W."
        )

        return {
            'I_load_A':           round(I_load, 3),
            'recommended_mm2':    recommended_mm2,
            'v_drop_pct':         round(v_drop_pct, 3),
            'v_drop_v':           round(v_drop_v, 3),
            'power_loss_w':       round(power_loss, 3),
            'current_capacity_a': round(capacity_derated, 2),
            'utilization_pct':    round(utilization, 1),
            'is_safe':            True,
            'score':              round(score, 1),
            'notes':              notes
        }

    def generate_dataset(self, n_samples: int = 2000) -> List[Dict]:
        """Generate synthetic training data."""
        rng = np.random.default_rng(43)
        dataset = []
        installations = list(INSTALLATION_DERATING.keys())
        circuit_types = list(MAX_VOLTAGE_DROP.keys())

        for _ in range(n_samples):
            params = {
                'load_watts':     rng.uniform(100, 12000),
                'voltage':        rng.choice([110, 220, 230, 240]),
                'power_factor':   rng.uniform(0.7, 1.0),
                'cable_length_m': rng.uniform(2, 150),
                'installation':   rng.choice(installations),
                'ambient_temp_c': int(rng.choice(list(TEMP_DERATING.keys()))),
                'circuit_type':   rng.choice(circuit_types),
            }
            result = self.evaluate(params)
            if result['is_safe']:
                dataset.append({**params, **result})

        return dataset


# =============================================================================
# SCENARIO 3: DEAD CIRCUIT FAULT DIAGNOSIS
# =============================================================================

# Fault types and their multimeter signatures
FAULT_SIGNATURES = {
    'open_circuit': {
        'description': 'Broken conductor or failed component — circuit path is incomplete.',
        'supply_voltage_present': True,
        'load_voltage':           0.0,     # No voltage at load
        'continuity':             False,   # No continuity
        'resistance_ohms':        'inf',   # Open = infinite resistance
        'current_a':              0.0,
        'fix': 'Locate break in conductor. Check connections, fuses, switches along the path.'
    },
    'short_circuit': {
        'description': 'Unintended low-resistance path between live and neutral/earth.',
        'supply_voltage_present': True,
        'load_voltage':           0.0,     # Breaker trips — no voltage
        'continuity':             True,
        'resistance_ohms':        'near_zero',
        'current_a':              'very_high',
        'fix': 'Isolate and test sections. Look for insulation damage, pinched cables, burnt components.'
    },
    'ground_fault': {
        'description': 'Live conductor contacting earth/ground — SAFETY HAZARD.',
        'supply_voltage_present': True,
        'load_voltage':           'partial',  # May have partial voltage
        'continuity':             True,
        'resistance_ohms':        'low_to_earth',
        'current_a':              'moderate',
        'fix': 'Immediately isolate circuit. Test each section to earth with insulation tester. Replace damaged cable.'
    },
    'overload': {
        'description': 'Load current exceeds protection rating — breaker trips under load.',
        'supply_voltage_present': True,
        'load_voltage':           'drops_under_load',
        'continuity':             True,
        'resistance_ohms':        'normal',
        'current_a':              'above_rating',
        'fix': 'Measure actual load current. Remove non-essential loads. Upsize breaker only if wire can handle it.'
    },
    'high_resistance_joint': {
        'description': 'Corroded or loose connection creating resistance in the path.',
        'supply_voltage_present': True,
        'load_voltage':           'lower_than_expected',
        'continuity':             True,    # Continuity present but degraded
        'resistance_ohms':        'elevated',
        'current_a':              'below_expected',
        'fix': 'Check all junction boxes and terminals. Look for heat discoloration. Clean or re-terminate connections.'
    }
}

class FaultDiagnosis:
    """
    Physics-based dead circuit fault diagnosis.

    Takes multimeter readings + observations as input.
    Returns ranked fault hypotheses with probability scores.

    Scoring logic:
        Each fault type has expected signatures.
        User readings are compared against signatures.
        Match score = weighted sum of matching indicators.
        Normalized to probability distribution across fault types.
    """

    def _score_fault(self, fault_type: str, readings: Dict) -> float:
        """Score how well readings match a fault signature. Returns 0–1."""
        sig = FAULT_SIGNATURES[fault_type]
        score = 0.0
        weight_total = 0.0

        # Supply voltage present at panel? (weight: 1.0)
        if 'supply_ok' in readings:
            weight_total += 1.0
            if readings['supply_ok'] == sig['supply_voltage_present']:
                score += 1.0

        # Voltage at load terminals (weight: 2.0 — most informative)
        if 'load_voltage_v' in readings:
            weight_total += 2.0
            v = readings['load_voltage_v']
            expected = sig['load_voltage']

            if expected == 0.0 and v < 5:
                score += 2.0
            elif expected == 'partial' and 5 <= v < 200:
                score += 2.0
            elif expected == 'lower_than_expected' and 150 <= v < 220:
                score += 2.0
            elif expected == 'drops_under_load':
                score += 1.0   # Partial match — need load test to confirm
            elif expected not in (0.0, 'partial', 'lower_than_expected', 'drops_under_load'):
                if v >= 210:
                    score += 2.0

        # Continuity check (weight: 2.0)
        if 'continuity' in readings:
            weight_total += 2.0
            if readings['continuity'] == sig['continuity']:
                score += 2.0

        # Resistance reading (weight: 1.5)
        if 'resistance_ohms' in readings:
            weight_total += 1.5
            r = readings['resistance_ohms']
            expected_r = sig['resistance_ohms']

            if expected_r == 'inf' and r > 1e6:
                score += 1.5
            elif expected_r == 'near_zero' and r < 1:
                score += 1.5
            elif expected_r == 'low_to_earth' and 1 <= r < 1000:
                score += 1.5
            elif expected_r == 'elevated' and 10 <= r < 10000:
                score += 1.5
            elif expected_r == 'normal' and 100 <= r < 1e6:
                score += 1.5

        # Breaker tripped? (weight: 1.0)
        if 'breaker_tripped' in readings:
            weight_total += 1.0
            tripped = readings['breaker_tripped']
            # Short circuit and overload cause trips; open circuit and HRJ do not
            if fault_type in ('short_circuit', 'overload') and tripped:
                score += 1.0
            elif fault_type in ('open_circuit', 'high_resistance_joint') and not tripped:
                score += 1.0
            elif fault_type == 'ground_fault':
                score += 0.5   # May or may not trip depending on protection type

        # Burning smell / visible damage (weight: 1.0)
        if 'visible_damage' in readings:
            weight_total += 1.0
            damage = readings['visible_damage']
            if damage and fault_type in ('short_circuit', 'ground_fault', 'overload'):
                score += 1.0
            elif not damage and fault_type in ('open_circuit', 'high_resistance_joint'):
                score += 1.0

        if weight_total == 0:
            return 0.2   # No information — uniform prior

        return score / weight_total

    def evaluate(self, readings: Dict) -> Dict:
        """
        Diagnose a dead circuit from multimeter readings.

        Inputs (readings):
            supply_ok         : bool — supply voltage present at distribution board
            load_voltage_v    : float — voltage measured at load terminals (V)
            continuity        : bool — continuity between source and load
            resistance_ohms   : float — resistance measured (use 1e9 for OL/open)
            breaker_tripped   : bool — breaker found tripped
            visible_damage    : bool — burn marks, melted insulation observed

        Outputs:
            diagnoses         : List of {fault, probability, description, fix} sorted by probability
            top_fault         : Most likely fault type
            confidence        : Probability of top fault (0–1)
            is_safe_to_proceed: False if ground fault suspected (safety warning)
            notes             : Summary
        """
        raw_scores = {}
        for fault_type in FAULT_SIGNATURES:
            raw_scores[fault_type] = self._score_fault(fault_type, readings)

        # Softmax normalization to get probabilities
        scores = np.array(list(raw_scores.values()))
        exp_scores = np.exp(scores * 3)   # Temperature scaling for sharper distribution
        probabilities = exp_scores / exp_scores.sum()

        diagnoses = []
        for i, (fault_type, prob) in enumerate(zip(raw_scores.keys(), probabilities)):
            sig = FAULT_SIGNATURES[fault_type]
            diagnoses.append({
                'fault':       fault_type,
                'probability': round(float(prob), 3),
                'description': sig['description'],
                'fix':         sig['fix']
            })

        diagnoses.sort(key=lambda x: x['probability'], reverse=True)
        top = diagnoses[0]

        is_safe = top['fault'] != 'ground_fault' or top['probability'] < 0.4

        notes = (
            f"Most likely fault: {top['fault'].replace('_', ' ').title()} "
            f"({top['probability']*100:.0f}% confidence). "
            f"{'⚠️ GROUND FAULT SUSPECTED — do not touch circuit until isolated.' if not is_safe else ''}"
        )

        return {
            'diagnoses':          diagnoses,
            'top_fault':          top['fault'],
            'confidence':         top['probability'],
            'is_safe_to_proceed': is_safe,
            'score':              float(top['probability'] * 100),
            'is_safe':            True,   # Always returns a result — safety flag is separate
            'notes':              notes
        }

    def generate_dataset(self, n_samples: int = 2000) -> List[Dict]:
        """Generate synthetic training data by simulating readings for known faults."""
        rng = np.random.default_rng(44)
        dataset = []
        fault_types = list(FAULT_SIGNATURES.keys())

        for _ in range(n_samples):
            # Pick a ground truth fault and simulate realistic (noisy) readings for it
            true_fault = rng.choice(fault_types)

            if true_fault == 'open_circuit':
                readings = {
                    'supply_ok':       True,
                    'load_voltage_v':  float(rng.uniform(0, 3)),
                    'continuity':      False,
                    'resistance_ohms': float(rng.uniform(1e6, 1e9)),
                    'breaker_tripped': False,
                    'visible_damage':  bool(rng.choice([True, False], p=[0.1, 0.9])),
                }
            elif true_fault == 'short_circuit':
                readings = {
                    'supply_ok':       True,
                    'load_voltage_v':  float(rng.uniform(0, 5)),
                    'continuity':      True,
                    'resistance_ohms': float(rng.uniform(0, 0.5)),
                    'breaker_tripped': True,
                    'visible_damage':  bool(rng.choice([True, False], p=[0.7, 0.3])),
                }
            elif true_fault == 'ground_fault':
                readings = {
                    'supply_ok':       True,
                    'load_voltage_v':  float(rng.uniform(50, 200)),
                    'continuity':      True,
                    'resistance_ohms': float(rng.uniform(1, 500)),
                    'breaker_tripped': bool(rng.choice([True, False])),
                    'visible_damage':  bool(rng.choice([True, False], p=[0.4, 0.6])),
                }
            elif true_fault == 'overload':
                readings = {
                    'supply_ok':       True,
                    'load_voltage_v':  float(rng.uniform(180, 230)),
                    'continuity':      True,
                    'resistance_ohms': float(rng.uniform(10, 1000)),
                    'breaker_tripped': True,
                    'visible_damage':  bool(rng.choice([True, False], p=[0.3, 0.7])),
                }
            else:  # high_resistance_joint
                readings = {
                    'supply_ok':       True,
                    'load_voltage_v':  float(rng.uniform(150, 215)),
                    'continuity':      True,
                    'resistance_ohms': float(rng.uniform(10, 5000)),
                    'breaker_tripped': False,
                    'visible_damage':  bool(rng.choice([True, False], p=[0.2, 0.8])),
                }

            result = self.evaluate(readings)
            dataset.append({
                'true_fault': true_fault,
                **readings,
                **result
            })

        return dataset


# =============================================================================
# UNIFIED INTERFACE — what the agent wires ML_model.py against
# =============================================================================

class VoltraPhysics:
    """
    Single entry point for all three scenarios.
    Maps scenario_type to the right physics engine.
    Drop-in replacement for CircuitPhysics in ML_model.py.
    """

    def __init__(self):
        self.fuse   = FuseSizing()
        self.wire   = WireSizing()
        self.fault  = FaultDiagnosis()

    def evaluate(self, scenario_type: str, params: Dict) -> Dict:
        """
        Unified evaluate call — mirrors CircuitPhysics.evaluate() signature.

        scenario_type: 'fuse' | 'wire' | 'fault'
        params: scenario-specific input dict
        """
        if scenario_type == 'fuse':
            return self.fuse.evaluate(params)
        elif scenario_type == 'wire':
            return self.wire.evaluate(params)
        elif scenario_type == 'fault':
            return self.fault.evaluate(params)
        else:
            raise ValueError(f"Unknown scenario_type: {scenario_type}. Use 'fuse', 'wire', or 'fault'.")

    def generate_dataset(self, scenario_type: str, n_samples: int = 2000) -> List[Dict]:
        """Generate synthetic training dataset for a given scenario."""
        if scenario_type == 'fuse':
            return self.fuse.generate_dataset(n_samples)
        elif scenario_type == 'wire':
            return self.wire.generate_dataset(n_samples)
        elif scenario_type == 'fault':
            return self.fault.generate_dataset(n_samples)
        else:
            raise ValueError(f"Unknown scenario_type: {scenario_type}")


# =============================================================================
# QUICK SANITY CHECK
# =============================================================================

if __name__ == '__main__':
    physics = VoltraPhysics()

    print("=== FUSE SIZING ===")
    r = physics.evaluate('fuse', {'load_watts': 3000, 'voltage': 230, 'power_factor': 0.9})
    print(f"  Load: {r['I_load_A']}A → Recommended: {r['recommended_A']}A breaker")
    print(f"  Utilization: {r['utilization_pct']}% | Score: {r['score']}")
    print(f"  {r['notes']}\n")

    print("=== WIRE SIZING ===")
    r = physics.evaluate('wire', {
        'load_watts': 2000, 'voltage': 230, 'cable_length_m': 40,
        'installation': 'conduit', 'ambient_temp_c': 40, 'circuit_type': 'power'
    })
    print(f"  Load: {r['I_load_A']}A → Recommended: {r['recommended_mm2']}mm² cable")
    print(f"  Voltage drop: {r['v_drop_pct']}% | Score: {r['score']}")
    print(f"  {r['notes']}\n")

    print("=== FAULT DIAGNOSIS ===")
    r = physics.evaluate('fault', {
        'supply_ok': True,
        'load_voltage_v': 0.5,
        'continuity': False,
        'resistance_ohms': 1e8,
        'breaker_tripped': False,
        'visible_damage': False
    })
    print(f"  Top fault: {r['top_fault']} ({r['confidence']*100:.0f}% confidence)")
    print(f"  Safe to proceed: {r['is_safe_to_proceed']}")
    print(f"  {r['notes']}")
    print(f"  All diagnoses:")
    for d in r['diagnoses']:
        print(f"    {d['fault']}: {d['probability']*100:.1f}%")