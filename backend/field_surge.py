# =============================================================================
# FIELD SURGE — ML Surrogate Engine for Voltra
# =============================================================================
# Rewired from ML_model.py to work with physics_engine.py (VoltraPhysics).
#
# Key changes from original ML_model.py:
#   - circuit_type  → scenario_type  with values 'fuse', 'wire', 'fault'
#   - CircuitPhysics.evaluate(V_supply, params, circuit_type)
#         → VoltraPhysics.evaluate(scenario_type, params)
#   - _extract_features() uses output keys from physics_engine.py
#   - Training target is 'score' (0–100) for all three scenarios
# =============================================================================

import logging
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.ensemble import GradientBoostingRegressor

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from physics_engine import VoltraPhysics

logger = logging.getLogger(__name__)


# =============================================================================
# ML SURROGATE MODEL — XGBoost + Gaussian Process
# =============================================================================

class MLSurrogate:
    """Machine learning surrogate with REAL XGBoost + Gaussian Process for active learning"""

    def __init__(self, scenario_type: str):
        self.scenario_type = scenario_type
        self.xgb_model = None
        self.gp_model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_trained = False
        self.training_size = 0
        self.best_score = 0.0  # Track best seen for acquisition
        self.X_observed = None
        self.y_observed = None

    def _extract_features(self, d: Dict) -> List[float]:
        """
        Extract features from a physics evaluation result dict.
        Feature vectors are built from the output keys of each scenario
        in physics_engine.py.
        """
        if self.scenario_type == 'fuse':
            # FuseSizing output keys: I_load_A, I_minimum_A, recommended_A,
            # next_up_A, utilization_pct, score
            I_load      = d.get('I_load_A', 0)
            I_minimum   = d.get('I_minimum_A', 0)
            recommended = d.get('recommended_A', 0) or 0
            next_up     = d.get('next_up_A', 0) or 0
            utilization = d.get('utilization_pct', 0)
            # Input params that influence scoring
            load_watts  = d.get('load_watts', 0)
            voltage     = d.get('voltage', 230)
            pf          = d.get('power_factor', 0.95)
            safety      = d.get('safety_factor', 1.25)
            n_circuits  = d.get('n_circuits', 1)
            return [
                np.log10(max(load_watts, 1)),       # Log wattage
                voltage / 240,                       # Normalized voltage
                pf,                                  # Power factor
                safety,                              # Safety factor
                n_circuits,                          # Number of circuits
                np.log10(max(I_load, 0.1)),          # Log load current
                np.log10(max(I_minimum, 0.1)),       # Log minimum rating
                np.log10(max(recommended, 1)),       # Log recommended breaker
                utilization / 100,                   # Normalized utilization
                I_load / (recommended + 1),          # Load-to-rating ratio
            ]

        elif self.scenario_type == 'wire':
            # WireSizing output keys: I_load_A, recommended_mm2, v_drop_pct,
            # v_drop_v, power_loss_w, current_capacity_a, utilization_pct, score
            I_load       = d.get('I_load_A', 0)
            rec_mm2      = d.get('recommended_mm2', 0) or 0
            v_drop_pct   = d.get('v_drop_pct', 0) or 0
            v_drop_v     = d.get('v_drop_v', 0) or 0
            power_loss   = d.get('power_loss_w', 0) or 0
            capacity     = d.get('current_capacity_a', 0) or 0
            utilization  = d.get('utilization_pct', 0) or 0
            # Input params
            load_watts   = d.get('load_watts', 0)
            cable_length = d.get('cable_length_m', 20)
            voltage      = d.get('voltage', 230)
            return [
                np.log10(max(load_watts, 1)),        # Log wattage
                np.log10(max(cable_length, 1)),       # Log cable length
                voltage / 240,                        # Normalized voltage
                np.log10(max(I_load, 0.1)),           # Log load current
                np.log10(max(rec_mm2, 0.1)),          # Log wire size
                v_drop_pct,                           # Raw voltage drop %
                np.log10(max(power_loss, 0.01)),      # Log power loss
                utilization / 100,                    # Normalized utilization
                I_load / (capacity + 0.1),            # Current utilization ratio
                v_drop_v / (voltage + 1),             # Voltage drop ratio
            ]

        else:  # fault
            # FaultDiagnosis output keys: confidence, top_fault (categorical),
            # is_safe_to_proceed, score
            # Input readings
            supply_ok   = float(d.get('supply_ok', True))
            load_v      = d.get('load_voltage_v', 0)
            continuity  = float(d.get('continuity', False))
            resistance  = d.get('resistance_ohms', 1e6)
            tripped     = float(d.get('breaker_tripped', False))
            damage      = float(d.get('visible_damage', False))
            confidence  = d.get('confidence', 0)
            return [
                supply_ok,                            # Binary: supply present
                np.clip(load_v / 230, 0, 1),          # Normalized load voltage
                continuity,                           # Binary: continuity
                np.log10(max(resistance, 0.01)),      # Log resistance
                tripped,                              # Binary: breaker tripped
                damage,                               # Binary: visible damage
                confidence,                           # Diagnosis confidence
                load_v,                               # Raw load voltage
            ]

    def train(self, designs: List[Dict]) -> bool:
        """Train on design evaluations with real XGBoost. Target = score."""

        # Filter to safe designs only
        safe_designs = [d for d in designs if d.get('is_safe', False)]
        if len(safe_designs) < 10:
            logger.warning(f"Not enough safe designs to train: {len(safe_designs)}")
            return False

        X_data = []
        y_data = []

        for d in safe_designs:
            features = self._extract_features(d)
            X_data.append(features)
            s = d.get('score', 0)
            y_data.append(s)
            self.best_score = max(self.best_score, s)

        X_array = np.array(X_data)
        y_array = np.array(y_data).reshape(-1, 1)

        # Store for acquisition function
        self.X_observed = X_array
        self.y_observed = y_array.ravel()

        X_scaled = self.scaler_X.fit_transform(X_array)
        y_scaled = self.scaler_y.fit_transform(y_array).ravel()

        # Train with REAL XGBoost or fallback
        try:
            if HAS_XGBOOST:
                self.xgb_model = xgb.XGBRegressor(
                    n_estimators=150,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=0
                )
                logger.info("Training with XGBoost")
            else:
                self.xgb_model = GradientBoostingRegressor(
                    n_estimators=150,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=42
                )
                logger.info("Training with sklearn GradientBoostingRegressor")

            self.xgb_model.fit(X_scaled, y_scaled)
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}")
            return False

        # Train Gaussian Process for uncertainty
        kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))
        self.gp_model = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=5,
            alpha=0.1,
            random_state=42
        )

        try:
            if len(X_scaled) > 200:
                indices = np.random.choice(len(X_scaled), 200, replace=False)
                self.gp_model.fit(X_scaled[indices], y_scaled[indices])
            else:
                self.gp_model.fit(X_scaled, y_scaled)
        except Exception as e:
            logger.warning(f"GP training failed, will use XGBoost only: {e}")
            self.gp_model = None

        self.is_trained = True
        self.training_size = len(X_data)
        logger.info(f"ML Surrogate trained on {self.training_size} designs, best_score={self.best_score:.1f}")
        return True

    def predict(self, params: dict) -> Tuple[float, float]:
        """Predict score and uncertainty"""
        if not self.is_trained:
            return 0.0, 100.0

        features = self._extract_features(params)
        X = np.array([features])

        try:
            X_scaled = self.scaler_X.transform(X)
            y_pred_scaled = self.xgb_model.predict(X_scaled)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))[0, 0]

            if self.gp_model is not None:
                _, std = self.gp_model.predict(X_scaled, return_std=True)
                uncertainty = std[0] * self.scaler_y.scale_[0]
            else:
                uncertainty = 5.0  # Default uncertainty

            return float(y_pred), float(max(uncertainty, 0.1))
        except Exception as e:
            logger.warning(f"Prediction failed: {e}")
            return 0.0, 100.0

    def acquisition_ei(self, params: dict, xi: float = 0.01) -> float:
        """Expected Improvement acquisition function for Bayesian optimization"""
        if not self.is_trained:
            return float('inf')  # High value = should explore

        mu, sigma = self.predict(params)

        if sigma <= 0:
            return 0.0

        # Expected Improvement
        with np.errstate(divide='ignore', invalid='ignore'):
            improvement = mu - self.best_score - xi
            Z = improvement / sigma
            ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei = np.where(sigma > 0, ei, 0.0)

        return float(ei)

    def acquisition_ucb(self, params: dict, kappa: float = 2.0) -> float:
        """Upper Confidence Bound acquisition function"""
        if not self.is_trained:
            return float('inf')

        mu, sigma = self.predict(params)
        return float(mu + kappa * sigma)  # Optimistic estimate

    def suggest_next_point(self, n_candidates: int = 100) -> Dict:
        """Suggest next point to evaluate using acquisition function"""
        if not self.is_trained:
            return {}

        best_ei = -float('inf')
        best_params = None

        for _ in range(n_candidates):
            # Generate random candidate based on scenario_type
            if self.scenario_type == 'fuse':
                params = {
                    'load_watts':    10 ** np.random.uniform(2, 4.2),  # 100–15000W
                    'voltage':       np.random.choice([110, 220, 230, 240]),
                    'power_factor':  np.random.uniform(0.6, 1.0),
                    'safety_factor': np.random.uniform(1.1, 1.5),
                    'n_circuits':    int(np.random.choice([1, 1, 1, 2, 3])),
                }
            elif self.scenario_type == 'wire':
                params = {
                    'load_watts':     10 ** np.random.uniform(2, 4.1),  # 100–12000W
                    'voltage':        np.random.choice([110, 220, 230, 240]),
                    'power_factor':   np.random.uniform(0.7, 1.0),
                    'cable_length_m': np.random.uniform(2, 150),
                    'installation':   np.random.choice(['open_air', 'conduit', 'enclosed', 'underground']),
                    'ambient_temp_c': int(np.random.choice([25, 30, 35, 40, 45, 50])),
                    'circuit_type':   np.random.choice(['lighting', 'power', 'motor']),
                }
            else:  # fault
                params = {
                    'supply_ok':       bool(np.random.choice([True, False], p=[0.9, 0.1])),
                    'load_voltage_v':  float(np.random.uniform(0, 230)),
                    'continuity':      bool(np.random.choice([True, False])),
                    'resistance_ohms': float(10 ** np.random.uniform(-1, 9)),
                    'breaker_tripped': bool(np.random.choice([True, False])),
                    'visible_damage':  bool(np.random.choice([True, False], p=[0.3, 0.7])),
                }

            ei = self.acquisition_ei(params)
            if ei > best_ei:
                best_ei = ei
                best_params = params

        return best_params if best_params else {}

    def get_feature_importance(self) -> Dict:
        """Get feature importance from XGBoost"""
        if not self.is_trained or self.xgb_model is None:
            return {}

        try:
            importance = self.xgb_model.feature_importances_

            if self.scenario_type == 'fuse':
                features = [
                    'log(watts)', 'voltage_norm', 'pf', 'safety_factor',
                    'n_circuits', 'log(I_load)', 'log(I_min)', 'log(breaker)',
                    'util_norm', 'load_ratio'
                ]
            elif self.scenario_type == 'wire':
                features = [
                    'log(watts)', 'log(length)', 'voltage_norm', 'log(I_load)',
                    'log(mm2)', 'v_drop_pct', 'log(P_loss)', 'util_norm',
                    'current_ratio', 'vdrop_ratio'
                ]
            else:  # fault
                features = [
                    'supply_ok', 'load_v_norm', 'continuity', 'log(resistance)',
                    'tripped', 'damage', 'confidence', 'load_v_raw'
                ]

            # Handle mismatch
            if len(importance) != len(features):
                features = [f'Feature_{i}' for i in range(len(importance))]

            return dict(zip(features, importance))
        except Exception as e:
            logger.warning(f"Could not get feature importance: {e}")
            return {}


# =============================================================================
# SCENARIO ENCODER — Vector Embeddings
# =============================================================================

class ScenarioEncoder:
    """Convert scenario evaluations to vectors for ML"""

    @staticmethod
    def encode(result: Dict, scenario_type: str) -> np.ndarray:
        """Result → Vector"""
        if scenario_type == 'fuse':
            I_load      = result.get('I_load_A', 0)
            recommended = result.get('recommended_A', 0) or 0
            utilization = result.get('utilization_pct', 0)
            score       = result.get('score', 0)
            vector = np.array([
                np.log10(max(I_load, 0.1)),
                np.log10(max(recommended, 1)),
                utilization / 100,
                score / 100,
                I_load / (recommended + 1),
            ])
        elif scenario_type == 'wire':
            I_load     = result.get('I_load_A', 0)
            rec_mm2    = result.get('recommended_mm2', 0) or 0
            v_drop_pct = result.get('v_drop_pct', 0) or 0
            power_loss = result.get('power_loss_w', 0) or 0
            score      = result.get('score', 0)
            vector = np.array([
                np.log10(max(I_load, 0.1)),
                np.log10(max(rec_mm2, 0.1)),
                v_drop_pct,
                np.log10(max(power_loss, 0.01)),
                score / 100,
            ])
        else:  # fault
            confidence = result.get('confidence', 0)
            score      = result.get('score', 0)
            # Encode top_fault as ordinal
            fault_map = {
                'open_circuit': 0, 'short_circuit': 1, 'ground_fault': 2,
                'overload': 3, 'high_resistance_joint': 4
            }
            fault_idx = fault_map.get(result.get('top_fault', ''), 2)
            vector = np.array([
                confidence,
                score / 100,
                float(result.get('is_safe_to_proceed', True)),
                fault_idx / 4,  # Normalized fault index
                len(result.get('diagnoses', [])) / 5,
            ])
        return vector


# =============================================================================
# SMART GRADIENT OPTIMIZER
# =============================================================================

class SmartGradientOptimizer:
    """Gradient descent with adaptive learning and safety recovery"""

    def __init__(self, physics: VoltraPhysics):
        self.physics = physics

    def optimize(self, scenario_type: str, goal: str,
                 learning_rate: float, max_iter: int = 150, design_id: int = 0) -> Dict:
        """Smart optimization with DIVERSITY injection"""

        # Initialize with DIFFERENT regions based on design_id
        params, param_names = self._initialize_diverse(scenario_type, design_id)

        path = []
        gradients = []
        unsafe_count = 0

        # INJECT RANDOMNESS
        actual_lr = learning_rate * np.random.uniform(0.7, 1.3)
        exploration_noise = 0.05 + np.random.uniform(0, 0.1)
        momentum = np.random.uniform(0.5, 0.9)
        velocity = {k: 0 for k in params.keys()}

        best_score_val = -999999
        no_improvement_count = 0

        for i in range(max_iter):
            # Evaluate via VoltraPhysics
            current = self.physics.evaluate(scenario_type, params)

            path.append({
                'iteration': i,
                **params,
                'score': current.get('score', 0),
                'is_safe': current.get('is_safe', False)
            })

            # Safety recovery
            if not current.get('is_safe', False):
                unsafe_count += 1
                if unsafe_count > 5:
                    params, _ = self._initialize_diverse(scenario_type, design_id)
                    unsafe_count = 0
                    actual_lr *= 0.5
                    velocity = {k: 0 for k in params.keys()}
                continue

            unsafe_count = 0

            # Compute gradient
            grad = self._compute_gradient(scenario_type, params, goal)

            grad_norm = np.sqrt(sum(g**2 for g in grad.values()))
            gradients.append({
                'iteration': i,
                **{f'grad_{k}': v for k, v in grad.items()},
                'grad_norm': grad_norm
            })

            # Adaptive LR
            current_score = self._score(current, goal)

            if current_score > best_score_val:
                best_score_val = current_score
                no_improvement_count = 0
                actual_lr *= 1.05
            else:
                no_improvement_count += 1
                if no_improvement_count > 10:
                    actual_lr *= 0.9
                    no_improvement_count = 0

            # Update with MOMENTUM
            for key in params.keys():
                if not isinstance(params[key], (int, float)):
                    continue  # Skip non-numeric params (e.g. installation type)
                grad_val = grad.get(key, 0)
                noise = np.random.randn() * exploration_noise * abs(grad_val)
                velocity[key] = momentum * velocity[key] + actual_lr * (grad_val + noise)
                params[key] += velocity[key]

            # Clamp
            params = self._clamp_params(params, scenario_type)

            # Convergence check
            if grad_norm < 0.005 and i > 30:
                break

        final = self.physics.evaluate(scenario_type, params)

        return {
            **final,
            **params,
            'optimization_path': path,
            'gradients': gradients,
            'iterations_used': len(path),
        }

    def _initialize_diverse(self, scenario_type: str, design_id: int) -> Tuple[Dict, List]:
        """Initialize in DIFFERENT regions"""

        np.random.seed(design_id)

        if scenario_type == 'fuse':
            region = design_id % 4
            if region == 0:
                params = {
                    'load_watts':    np.random.uniform(100, 2000),
                    'voltage':       230,
                    'power_factor':  np.random.uniform(0.7, 0.85),
                    'safety_factor': np.random.uniform(1.1, 1.25),
                    'n_circuits':    1,
                }
            elif region == 1:
                params = {
                    'load_watts':    np.random.uniform(2000, 5000),
                    'voltage':       230,
                    'power_factor':  np.random.uniform(0.85, 0.95),
                    'safety_factor': np.random.uniform(1.2, 1.35),
                    'n_circuits':    1,
                }
            elif region == 2:
                params = {
                    'load_watts':    np.random.uniform(5000, 10000),
                    'voltage':       230,
                    'power_factor':  np.random.uniform(0.9, 1.0),
                    'safety_factor': np.random.uniform(1.25, 1.5),
                    'n_circuits':    int(np.random.choice([1, 2])),
                }
            else:
                params = {
                    'load_watts':    np.random.uniform(100, 15000),
                    'voltage':       float(np.random.choice([110, 220, 230, 240])),
                    'power_factor':  np.random.uniform(0.6, 1.0),
                    'safety_factor': np.random.uniform(1.1, 1.5),
                    'n_circuits':    int(np.random.choice([1, 2, 3])),
                }
            names = ['load_watts', 'power_factor', 'safety_factor']

        elif scenario_type == 'wire':
            region = design_id % 3
            if region == 0:
                params = {
                    'load_watts':     np.random.uniform(100, 3000),
                    'voltage':        230,
                    'power_factor':   np.random.uniform(0.8, 1.0),
                    'cable_length_m': np.random.uniform(2, 30),
                    'installation':   'conduit',
                    'ambient_temp_c': 30,
                    'circuit_type':   'power',
                }
            elif region == 1:
                params = {
                    'load_watts':     np.random.uniform(3000, 8000),
                    'voltage':        230,
                    'power_factor':   np.random.uniform(0.7, 0.95),
                    'cable_length_m': np.random.uniform(30, 80),
                    'installation':   'enclosed',
                    'ambient_temp_c': 35,
                    'circuit_type':   'power',
                }
            else:
                params = {
                    'load_watts':     np.random.uniform(8000, 12000),
                    'voltage':        230,
                    'power_factor':   np.random.uniform(0.7, 0.9),
                    'cable_length_m': np.random.uniform(80, 150),
                    'installation':   'open_air',
                    'ambient_temp_c': 40,
                    'circuit_type':   'motor',
                }
            names = ['load_watts', 'power_factor', 'cable_length_m']

        else:  # fault — readings-based, treat numeric readings as optimizable
            region = design_id % 3
            if region == 0:
                params = {
                    'supply_ok':       True,
                    'load_voltage_v':  float(np.random.uniform(0, 5)),
                    'continuity':      False,
                    'resistance_ohms': float(np.random.uniform(1e6, 1e9)),
                    'breaker_tripped': False,
                    'visible_damage':  False,
                }
            elif region == 1:
                params = {
                    'supply_ok':       True,
                    'load_voltage_v':  float(np.random.uniform(0, 5)),
                    'continuity':      True,
                    'resistance_ohms': float(np.random.uniform(0, 1)),
                    'breaker_tripped': True,
                    'visible_damage':  True,
                }
            else:
                params = {
                    'supply_ok':       True,
                    'load_voltage_v':  float(np.random.uniform(50, 200)),
                    'continuity':      True,
                    'resistance_ohms': float(np.random.uniform(1, 500)),
                    'breaker_tripped': bool(np.random.choice([True, False])),
                    'visible_damage':  bool(np.random.choice([True, False])),
                }
            names = ['load_voltage_v', 'resistance_ohms']

        # Reset seed
        np.random.seed(None)

        return params, names

    def _compute_gradient(self, scenario_type: str, params: Dict, goal: str) -> Dict:
        """Compute gradient for numeric parameters"""

        base = self.physics.evaluate(scenario_type, params)
        base_score = self._score(base, goal)

        gradients = {}
        delta = 0.1

        for key in params.keys():
            if not isinstance(params[key], (int, float)):
                continue  # Skip non-numeric (e.g. 'installation', 'circuit_type')
            if isinstance(params[key], bool):
                continue  # Skip boolean readings

            # Compute derivative
            params_plus = params.copy()
            params_plus[key] = params[key] + delta

            result_plus = self.physics.evaluate(scenario_type, params_plus)
            score_plus = self._score(result_plus, goal)

            gradients[key] = (score_plus - base_score) / delta

        return gradients

    def _score(self, result: Dict, goal: str) -> float:
        """Score based on optimization goal — target is always 'score' from physics"""
        if not result.get('is_safe', False):
            return -1000  # Heavy penalty

        physics_score = result.get('score', 0)

        if goal == 'score':
            return physics_score
        elif goal == 'utilization':
            # Prefer utilization in the sweet spot (60–80%)
            util = result.get('utilization_pct', 50)
            return physics_score - abs(util - 70) * 0.5
        elif goal == 'safety':
            # Maximize score while penalizing high utilization
            util = result.get('utilization_pct', 50)
            return physics_score + max(0, 80 - util) * 0.3
        else:  # balanced
            return physics_score

    def _clamp_params(self, params: Dict, scenario_type: str) -> Dict:
        """Clamp to valid ranges"""
        if scenario_type == 'fuse':
            params['load_watts']    = np.clip(params['load_watts'], 50, 20000)
            params['power_factor']  = np.clip(params['power_factor'], 0.6, 1.0)
            params['safety_factor'] = np.clip(params['safety_factor'], 1.0, 2.0)
        elif scenario_type == 'wire':
            params['load_watts']     = np.clip(params['load_watts'], 50, 20000)
            params['power_factor']   = np.clip(params['power_factor'], 0.6, 1.0)
            params['cable_length_m'] = np.clip(params['cable_length_m'], 1, 300)
        else:  # fault
            params['load_voltage_v']  = np.clip(params.get('load_voltage_v', 0), 0, 240)
            params['resistance_ohms'] = np.clip(params.get('resistance_ohms', 1e6), 0, 1e10)

        return params


# =============================================================================
# SCENARIO MUTATOR — NAS-Style Architecture Exploration
# =============================================================================

class ScenarioMutator:
    """Mutates scenario parameters to explore novel configurations — inspired by NEAT/NVIDIA"""

    def __init__(self, scenario_type: str):
        self.scenario_type = scenario_type

    def mutate(self, design: Dict, mutation_strength: float = 0.15) -> Dict:
        """Apply random mutations — Gaussian perturbation with adaptive step"""
        mutated = design.copy()

        # Keys that are result-only, not tunable
        skip_keys = {
            'I_load_A', 'I_minimum_A', 'recommended_A', 'next_up_A',
            'utilization_pct', 'score', 'is_safe', 'notes',
            'recommended_mm2', 'v_drop_pct', 'v_drop_v', 'power_loss_w',
            'current_capacity_a', 'diagnoses', 'top_fault', 'confidence',
            'is_safe_to_proceed', 'optimization_path', 'gradients',
            'iterations_used',
        }

        for key in mutated:
            if key in skip_keys:
                continue

            if isinstance(mutated[key], (int, float)) and not isinstance(mutated[key], bool):
                # Log-scale mutation for large-range parameters
                if key in ['load_watts', 'cable_length_m', 'resistance_ohms'] and mutated[key] > 0:
                    log_val = np.log10(max(mutated[key], 0.1))
                    log_val += np.random.randn() * mutation_strength
                    mutated[key] = 10 ** log_val
                else:
                    # Linear mutation for bounded parameters
                    mutated[key] *= (1 + np.random.randn() * mutation_strength)

        return mutated

    def crossover(self, parent1: Dict, parent2: Dict) -> Dict:
        """Combine two designs — genetic algorithm style"""
        child = {}

        if self.scenario_type == 'fuse':
            param_keys = ['load_watts', 'voltage', 'power_factor', 'safety_factor', 'n_circuits']
        elif self.scenario_type == 'wire':
            param_keys = ['load_watts', 'voltage', 'power_factor', 'cable_length_m']
        else:  # fault
            param_keys = ['load_voltage_v', 'resistance_ohms']

        for key in param_keys:
            if key in parent1 and key in parent2:
                if isinstance(parent1[key], (int, float)) and not isinstance(parent1[key], bool):
                    alpha = np.random.uniform(0.3, 0.7)
                    child[key] = alpha * parent1[key] + (1 - alpha) * parent2[key]
                else:
                    child[key] = np.random.choice([parent1[key], parent2[key]])
            elif key in parent1:
                child[key] = parent1[key]
            elif key in parent2:
                child[key] = parent2[key]

        # Copy non-numeric params from parent1
        for key in parent1:
            if key not in child and not isinstance(parent1[key], (int, float)):
                child[key] = parent1[key]

        return child

    def latin_hypercube_init(self, n_samples: int) -> List[Dict]:
        """Generate diverse initial designs using Latin Hypercube Sampling"""
        designs = []

        if self.scenario_type == 'fuse':
            watts_samples = np.linspace(2, 4.2, n_samples)   # log10 scale (100–15000W)
            pf_samples    = np.linspace(0.6, 1.0, n_samples)
            sf_samples    = np.linspace(1.1, 1.5, n_samples)

            np.random.shuffle(watts_samples)
            np.random.shuffle(pf_samples)
            np.random.shuffle(sf_samples)

            for i in range(n_samples):
                designs.append({
                    'load_watts':    10 ** watts_samples[i],
                    'voltage':       float(np.random.choice([110, 220, 230, 240])),
                    'power_factor':  pf_samples[i],
                    'safety_factor': sf_samples[i],
                    'n_circuits':    int(np.random.choice([1, 1, 2])),
                })

        elif self.scenario_type == 'wire':
            watts_samples  = np.linspace(2, 4.1, n_samples)   # log10
            length_samples = np.linspace(2, 150, n_samples)
            pf_samples     = np.linspace(0.7, 1.0, n_samples)

            np.random.shuffle(watts_samples)
            np.random.shuffle(length_samples)
            np.random.shuffle(pf_samples)

            installations = ['open_air', 'conduit', 'enclosed', 'underground']
            circuit_types = ['lighting', 'power', 'motor']

            for i in range(n_samples):
                designs.append({
                    'load_watts':     10 ** watts_samples[i],
                    'voltage':        float(np.random.choice([110, 220, 230, 240])),
                    'power_factor':   pf_samples[i],
                    'cable_length_m': length_samples[i],
                    'installation':   np.random.choice(installations),
                    'ambient_temp_c': int(np.random.choice([25, 30, 35, 40, 45, 50])),
                    'circuit_type':   np.random.choice(circuit_types),
                })

        else:  # fault
            load_v_samples = np.linspace(0, 230, n_samples)
            res_samples    = np.linspace(-1, 9, n_samples)  # log10

            np.random.shuffle(load_v_samples)
            np.random.shuffle(res_samples)

            for i in range(n_samples):
                designs.append({
                    'supply_ok':       bool(np.random.choice([True, False], p=[0.9, 0.1])),
                    'load_voltage_v':  float(load_v_samples[i]),
                    'continuity':      bool(np.random.choice([True, False])),
                    'resistance_ohms': float(10 ** res_samples[i]),
                    'breaker_tripped': bool(np.random.choice([True, False])),
                    'visible_damage':  bool(np.random.choice([True, False], p=[0.3, 0.7])),
                })

        return designs


# =============================================================================
# PROGRESSIVE OPTIMIZER
# =============================================================================

class ProgressiveOptimizer:
    """Ensures each generation improves on previous best — inspired by Noyron/NVIDIA"""

    def __init__(self, physics: VoltraPhysics, surrogate: MLSurrogate = None):
        self.physics = physics
        self.surrogate = surrogate
        self.mutator = None
        self.best_design = None
        self.best_score = 0.0
        self.generation_history = []
        self.novelty_archive = []

    def set_scenario_type(self, scenario_type: str):
        self.mutator = ScenarioMutator(scenario_type)

    def optimize_next(self, scenario_type: str, goal: str,
                      n_mutations: int = 5, use_surrogate: bool = True) -> Dict:
        """Generate new design that attempts to beat previous best"""

        if self.mutator is None:
            self.set_scenario_type(scenario_type)

        candidates = []

        if self.best_design is not None:
            for _ in range(n_mutations):
                mutated = self.mutator.mutate(self.best_design, mutation_strength=0.2)
                candidates.append(mutated)

            if use_surrogate and self.surrogate and self.surrogate.is_trained:
                for _ in range(n_mutations):
                    suggested = self.surrogate.suggest_next_point(n_candidates=50)
                    if suggested:
                        candidates.append(suggested)

            if len(self.novelty_archive) >= 2:
                for _ in range(2):
                    parent2 = np.random.choice(self.novelty_archive)
                    child = self.mutator.crossover(self.best_design, parent2)
                    candidates.append(child)
        else:
            candidates = self.mutator.latin_hypercube_init(n_mutations * 2)

        best_candidate = None
        current_best = self.best_score

        for candidate in candidates:
            result = self.physics.evaluate(scenario_type, candidate)

            if result.get('is_safe', False) and result.get('score', 0) > current_best:
                current_best = result['score']
                best_candidate = {**result, **candidate}

        if best_candidate is not None:
            self.best_design = best_candidate
            self.best_score = current_best
            self.generation_history.append({
                'generation': len(self.generation_history),
                'score': current_best
            })

            if self._is_novel(best_candidate):
                self.novelty_archive.append(best_candidate)
                if len(self.novelty_archive) > 50:
                    self.novelty_archive.pop(0)

            logger.info(f"Progressive: New best score = {current_best:.1f}")
            return best_candidate

        return self._explore_novel_space(scenario_type)

    def _is_novel(self, design: Dict, threshold: float = 0.1) -> bool:
        """Check if design is sufficiently different from archive"""
        if not self.novelty_archive:
            return True

        # Comparable numeric keys per scenario
        compare_keys = {
            'fuse':  ['load_watts', 'power_factor', 'safety_factor'],
            'wire':  ['load_watts', 'cable_length_m', 'power_factor'],
            'fault': ['load_voltage_v', 'resistance_ohms'],
        }
        scenario = self.mutator.scenario_type if self.mutator else 'fuse'
        keys = compare_keys.get(scenario, [])

        for archived in self.novelty_archive:
            distance = 0
            count = 0
            for key in keys:
                if key in design and key in archived:
                    rel_diff = abs(design[key] - archived[key]) / (abs(archived[key]) + 1e-6)
                    distance += rel_diff
                    count += 1

            if count > 0 and distance / count < threshold:
                return False

        return True

    def _explore_novel_space(self, scenario_type: str) -> Dict:
        """Aggressive exploration when no improvement found"""
        logger.info("Progressive: Exploring novel space...")

        candidates = self.mutator.latin_hypercube_init(20)

        best_result = None
        best_s = 0

        for candidate in candidates:
            result = self.physics.evaluate(scenario_type, candidate)

            if result.get('is_safe', False):
                novelty_score = 1.0 if self._is_novel(candidate) else 0.5
                adjusted = result.get('score', 0) * novelty_score

                if adjusted > best_s:
                    best_s = adjusted
                    best_result = {**result, **candidate}

        if best_result:
            logger.info(f"Progressive: Novel design found with score = {best_result.get('score', 0):.1f}")
            return best_result

        return {}
