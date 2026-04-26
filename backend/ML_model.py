# =============================================================================
# ML SURROGATE MODEL - XGBoost + Gaussian Process
# =============================================================================

class MLSurrogate:
    """Machine learning surrogate with REAL XGBoost + Gaussian Process for active learning"""
    
    def __init__(self, circuit_type: str):
        self.circuit_type = circuit_type
        self.xgb_model = None
        self.gp_model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_trained = False
        self.training_size = 0
        self.best_efficiency = 0.0  # Track best seen for acquisition
        self.X_observed = None
        self.y_observed = None
    
    def _extract_features(self, d: Dict, V_supply: float) -> List[float]:
        """Extract features from design dict"""
        if self.circuit_type == 'led':
            R = d.get('R', 0)
            V_led = d.get('V_led', 0)
            I_mA = d.get('I_mA', 0)
            return [
                np.log10(max(R, 1)),  # Log scale for better learning
                V_led,
                np.log10(max(I_mA, 0.1)),
                V_supply,
                R * I_mA / 1000,  # Power term
                V_led / (I_mA + 0.1) * 100,  # Efficiency proxy
                (V_supply - V_led) / (R + 1) * 1000  # Ohm's law current
            ]
        elif self.circuit_type == 'regulator':
            R_load = d.get('R_load', 0)
            V_out = d.get('V_out', 5.0)
            return [
                np.log10(max(R_load, 1)),
                V_out,
                V_supply,
                V_supply - V_out,  # Dropout
                V_out / R_load if R_load > 0 else 0  # Current
            ]
        else:  # buck
            duty = d.get('duty_cycle', d.get('duty', 0))
            if duty > 1:
                duty = duty / 100  # Normalize if percentage
            L_uH = d.get('L_uH', 0)
            R_load = d.get('R_load', 0)
            return [
                duty,
                np.log10(max(L_uH, 1)),
                np.log10(max(R_load, 1)),
                V_supply,
                duty * V_supply  # Output voltage estimate
            ]
    
    def train(self, designs: List[Dict], V_supply: float) -> bool:
        """Train on design evaluations with real XGBoost"""
        
        # Filter to safe designs only
        safe_designs = [d for d in designs if d.get('is_safe', False)]
        if len(safe_designs) < 10:
            logger.warning(f"Not enough safe designs to train: {len(safe_designs)}")
            return False
        
        X_data = []
        y_data = []
        
        for d in safe_designs:
            features = self._extract_features(d, V_supply)
            X_data.append(features)
            eff = d.get('efficiency', 0)
            y_data.append(eff)
            self.best_efficiency = max(self.best_efficiency, eff)
        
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
        logger.info(f"ML Surrogate trained on {self.training_size} designs, best_eff={self.best_efficiency:.1f}%")
        return True
    
    def predict(self, params: dict, V_supply: float) -> Tuple[float, float]:
        """Predict efficiency and uncertainty"""
        if not self.is_trained:
            return 0.0, 100.0
        
        features = self._extract_features(params, V_supply)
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
    
    def acquisition_ei(self, params: dict, V_supply: float, xi: float = 0.01) -> float:
        """Expected Improvement acquisition function for Bayesian optimization"""
        if not self.is_trained:
            return float('inf')  # High value = should explore
        
        mu, sigma = self.predict(params, V_supply)
        
        if sigma <= 0:
            return 0.0
        
        # Expected Improvement
        with np.errstate(divide='ignore', invalid='ignore'):
            improvement = mu - self.best_efficiency - xi
            Z = improvement / sigma
            ei = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei = np.where(sigma > 0, ei, 0.0)
        
        return float(ei)
    
    def acquisition_ucb(self, params: dict, V_supply: float, kappa: float = 2.0) -> float:
        """Upper Confidence Bound acquisition function"""
        if not self.is_trained:
            return float('inf')
        
        mu, sigma = self.predict(params, V_supply)
        return float(mu + kappa * sigma)  # Optimistic estimate
    
    def suggest_next_point(self, V_supply: float, n_candidates: int = 100) -> Dict:
        """Suggest next point to evaluate using acquisition function"""
        if not self.is_trained:
            return {}
        
        best_ei = -float('inf')
        best_params = None
        
        for _ in range(n_candidates):
            # Generate random candidate
            if self.circuit_type == 'led':
                params = {
                    'R': 10 ** np.random.uniform(1, 5),  # 10 to 100k
                    'V_led': np.random.uniform(0.5, 12),
                    'I_mA': 10 ** np.random.uniform(-1, 3)  # 0.1 to 1000
                }
            elif self.circuit_type == 'regulator':
                params = {
                    'R_load': 10 ** np.random.uniform(0, 3),
                    'V_out': 5.0
                }
            else:
                params = {
                    'duty': np.random.uniform(0.05, 0.95),
                    'L_uH': 10 ** np.random.uniform(0, 3),
                    'R_load': 10 ** np.random.uniform(0, 3)
                }
            
            ei = self.acquisition_ei(params, V_supply)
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
            
            if self.circuit_type == 'led':
                features = ['log(R)', 'V_led', 'log(I)', 'V_supply', 'Power', 'Eff_proxy', 'I_ohm']
            elif self.circuit_type == 'regulator':
                features = ['log(R_load)', 'V_out', 'V_supply', 'Dropout', 'Current']
            else:
                features = ['Duty', 'log(L)', 'log(R)', 'V_supply', 'V_out_est']
            
            # Handle mismatch
            if len(importance) != len(features):
                features = [f'Feature_{i}' for i in range(len(importance))]
            
            return dict(zip(features, importance))
        except Exception as e:
            logger.warning(f"Could not get feature importance: {e}")
            return {}

# =============================================================================
# CIRCUIT ENCODER - Vector Embeddings
# =============================================================================

class CircuitEncoder:
    """Convert circuits to vectors for ML"""
    
    @staticmethod
    def encode(R: float, V_led: float, I_mA: float, circuit_type: str = 'led') -> np.ndarray:
        """Circuit → Vector"""
        if circuit_type == 'led':
            vector = np.array([
                np.log10(max(R, 1)),           # Log resistance
                V_led,                          # Voltage
                I_mA / 10,                      # Scaled current
                R * I_mA / 1000,                # Power term
                V_led / (I_mA + 0.1) * 1000     # Efficiency proxy
            ])
        elif circuit_type == 'regulator':
            vector = np.array([
                np.log10(max(R, 1)),
                V_led,  # V_out
                I_mA / 10,
                R * I_mA / 1000,
                5.0  # Fixed for LM7805
            ])
        else:  # buck
            vector = np.array([
                R / 100,  # duty cycle
                V_led / 10,  # V_out
                I_mA / 100,  # L_uH scaled
                R * I_mA / 10000,
                V_led / (I_mA + 1)
            ])
        return vector
# =============================================================================
# SMART GRADIENT OPTIMIZER
# =============================================================================

class SmartGradientOptimizer:
    """Gradient descent with adaptive learning and safety recovery"""
    
    def __init__(self, physics: CircuitPhysics):
        self.physics = physics
    
    def optimize(self, V_supply: float, circuit_type: str, goal: str,
                 learning_rate: float, max_iter: int = 150, design_id: int = 0,
                 target_current: Optional[float] = None) -> Dict:
        """Smart optimization with DIVERSITY injection and current targeting"""
        
        # Initialize with DIFFERENT regions based on design_id
        params, param_names = self._initialize_diverse(circuit_type, V_supply, goal, design_id, target_current)
        
        path = []
        gradients = []
        unsafe_count = 0
        
        # INJECT RANDOMNESS
        actual_lr = learning_rate * np.random.uniform(0.7, 1.3)
        exploration_noise = 0.05 + np.random.uniform(0, 0.1)
        momentum = np.random.uniform(0.5, 0.9)
        velocity = {k: 0 for k in params.keys()}
        
        best_score = -999999
        no_improvement_count = 0
        
        for i in range(max_iter):
            # Evaluate
            current = self.physics.evaluate(V_supply, params, circuit_type)
            
            path.append({
                'iteration': i,
                **params,
                'efficiency': current['efficiency'],
                'power': current['power_mW'],
                'is_safe': current['is_safe']
            })
            
            # Safety recovery
            if not current['is_safe']:
                unsafe_count += 1
                if unsafe_count > 5:
                    params, _ = self._initialize_diverse(circuit_type, V_supply, goal, design_id, target_current)
                    unsafe_count = 0
                    actual_lr *= 0.5
                    velocity = {k: 0 for k in params.keys()}
                continue
            
            unsafe_count = 0
            
            # Compute gradient WITH current penalty
            grad = self._compute_gradient(V_supply, params, circuit_type, goal, target_current)
            
            grad_norm = np.sqrt(sum(g**2 for g in grad.values()))
            gradients.append({
                'iteration': i,
                **{f'grad_{k}': v for k, v in grad.items()},
                'grad_norm': grad_norm
            })
            
            # Adaptive LR
            current_score = self._score(current, goal, target_current)
            
            if current_score > best_score:
                best_score = current_score
                no_improvement_count = 0
                actual_lr *= 1.05
            else:
                no_improvement_count += 1
                if no_improvement_count > 10:
                    actual_lr *= 0.9
                    no_improvement_count = 0
            
            # Update with MOMENTUM
            for key in params.keys():
                grad_val = grad.get(key, 0)
                noise = np.random.randn() * exploration_noise * abs(grad_val)
                velocity[key] = momentum * velocity[key] + actual_lr * (grad_val + noise)
                params[key] += velocity[key]
            
            # Clamp
            params = self._clamp_params(params, circuit_type)
            
            # Convergence check
            if grad_norm < 0.005 and i > 30:
                break
        
        final = self.physics.evaluate(V_supply, params, circuit_type)
        
        return {
            **final,
            **params,
            'optimization_path': path,
            'gradients': gradients,
            'iterations_used': len(path),
            'target_current': target_current
        }
    
    def _initialize_diverse(self, circuit_type: str, V_supply: float, goal: str, 
                           design_id: int, target_current: Optional[float] = None) -> Tuple[Dict, List]:
        """Initialize in DIFFERENT regions with current targeting"""
        
        np.random.seed(design_id)
        
        if circuit_type == 'led':
            region = design_id % 4
            
            # If target current specified, calculate ideal R first
            if target_current is not None:
                # Start near ideal resistance for target current
                V_led_estimate = 2.0 + np.random.uniform(-0.3, 0.3)
                R_ideal = (V_supply - V_led_estimate) / (target_current / 1000)
                R_ideal = np.clip(R_ideal, 100, 1500)
                
                # Add region-based variation around ideal
                if region == 0:
                    R_base = R_ideal * np.random.uniform(0.7, 0.9)
                    I_base = target_current * np.random.uniform(0.9, 1.1)
                elif region == 1:
                    R_base = R_ideal * np.random.uniform(0.9, 1.1)
                    I_base = target_current * np.random.uniform(0.95, 1.05)
                elif region == 2:
                    R_base = R_ideal * np.random.uniform(1.1, 1.3)
                    I_base = target_current * np.random.uniform(0.85, 0.95)
                else:
                    R_base = R_ideal * np.random.uniform(0.8, 1.2)
                    I_base = target_current * np.random.uniform(0.9, 1.1)
                
                params = {
                    'R': np.clip(R_base, 100, 1500),
                    'V_led': V_led_estimate,
                    'I_mA': np.clip(I_base, 8, 28)
                }
            else:
                # Original region-based initialization
                if region == 0:
                    params = {
                        'R': np.random.uniform(100, 400),
                        'V_led': np.random.uniform(1.8, 2.5),
                        'I_mA': np.random.uniform(20, 28)
                    }
                elif region == 1:
                    params = {
                        'R': np.random.uniform(400, 800),
                        'V_led': np.random.uniform(2.0, 2.8),
                        'I_mA': np.random.uniform(15, 22)
                    }
                elif region == 2:
                    params = {
                        'R': np.random.uniform(800, 1300),
                        'V_led': np.random.uniform(2.2, 3.0),
                        'I_mA': np.random.uniform(8, 15)
                    }
                else:
                    params = {
                        'R': np.random.uniform(100, 1500),
                        'V_led': np.random.uniform(1.8, 3.3),
                        'I_mA': np.random.uniform(8, 28)
                    }
            
            names = ['R', 'V_led', 'I_mA']
            
        elif circuit_type == 'regulator':
            region = design_id % 3
            if region == 0:
                params = {'R_load': np.random.uniform(20, 100), 'V_out': 5.0}
            elif region == 1:
                params = {'R_load': np.random.uniform(100, 250), 'V_out': 5.0}
            else:
                params = {'R_load': np.random.uniform(250, 400), 'V_out': 5.0}
            names = ['R_load', 'V_out']
            
        else:  # buck
            region = design_id % 3
            if region == 0:
                params = {
                    'duty': np.random.uniform(0.2, 0.4),
                    'L_uH': np.random.uniform(20, 150),
                    'R_load': np.random.uniform(10, 60)
                }
            elif region == 1:
                params = {
                    'duty': np.random.uniform(0.4, 0.6),
                    'L_uH': np.random.uniform(150, 350),
                    'R_load': np.random.uniform(60, 110)
                }
            else:
                params = {
                    'duty': np.random.uniform(0.6, 0.8),
                    'L_uH': np.random.uniform(350, 500),
                    'R_load': np.random.uniform(110, 150)
                }
            names = ['duty', 'L_uH', 'R_load']
        
        # Reset seed
        np.random.seed(None)
        
        return params, names
    
    def _compute_gradient(self, V_supply: float, params: Dict, 
                          circuit_type: str, goal: str, target_current: Optional[float] = None) -> Dict:
        """Compute gradient for all parameters WITH current penalty"""
        
        base = self.physics.evaluate(V_supply, params, circuit_type)
        base_score = self._score(base, goal, target_current)
        
        gradients = {}
        delta = 0.1
        
        for key in params.keys():
            if key == 'V_out' and circuit_type == 'regulator':
                continue  # Fixed parameter
            
            # Compute derivative
            params_plus = params.copy()
            params_plus[key] = params[key] + delta
            
            result_plus = self.physics.evaluate(V_supply, params_plus, circuit_type)
            score_plus = self._score(result_plus, goal, target_current)
            
            gradients[key] = (score_plus - base_score) / delta
        
        return gradients
    
    def _score(self, result: Dict, goal: str, target_current: Optional[float] = None) -> float:
        """Score based on optimization goal WITH current target penalty"""
        if not result['is_safe']:
            return -1000  # Heavy penalty
        
        base_score = 0
        
        if goal == 'efficiency':
            base_score = result['efficiency']
        elif goal == 'power':
            base_score = -result['power_mW']
        elif goal == 'cost':
            base_score = result['efficiency'] - result['current_actual'] * 0.1
        else:  # balanced
            base_score = result['efficiency'] - result['power_mW'] * 0.05
        
        # CURRENT TARGET PENALTY (if specified)
        if target_current is not None:
            actual_current = result.get('current_actual', 0)
            current_error = abs(actual_current - target_current)
            
            # Penalty scales with deviation
            if current_error < 2:  # Within 2mA tolerance
                penalty = 0
            elif current_error < 5:  # 2-5mA off
                penalty = current_error * 2
            else:  # >5mA off - heavy penalty
                penalty = 10 + current_error * 5
            
            base_score -= penalty
            
            logger.debug(f"Current: target={target_current:.1f}mA, actual={actual_current:.1f}mA, error={current_error:.1f}mA, penalty={penalty:.1f}")
        
        return base_score
    
    def _clamp_params(self, params: Dict, circuit_type: str) -> Dict:
        """Clamp to valid ranges"""
        if circuit_type == 'led':
            params['R'] = np.clip(params['R'], 1, 100000)  # Wide exploration range
            params['V_led'] = np.clip(params['V_led'], 0.5, 12.0)  # Wide LED types (IR to UV)
            params['I_mA'] = np.clip(params['I_mA'], 0.01, 1000)  # µLEDs to power LEDs
        elif circuit_type == 'regulator':
            params['R_load'] = np.clip(params['R_load'], 0.5, 10000)  # Very wide load range
        else:
            params['duty'] = np.clip(params['duty'], 0.01, 0.99)  # Nearly full range
            params['L_uH'] = np.clip(params['L_uH'], 0.1, 10000)  # Tiny to large inductors
            params['R_load'] = np.clip(params['R_load'], 0.5, 10000)  # Wide range
        
        return params

# =============================================================================
# CIRCUIT MUTATOR - NAS-Style Architecture Exploration
# =============================================================================

class CircuitMutator:
    """Mutates circuit designs to explore novel architectures - inspired by NEAT/NVIDIA"""
    
    def __init__(self, circuit_type: str):
        self.circuit_type = circuit_type
    
    def mutate(self, design: Dict, mutation_strength: float = 0.15) -> Dict:
        """Apply random mutations - Gaussian perturbation with adaptive step"""
        mutated = design.copy()
        
        for key in mutated:
            if key in ['efficiency', 'power_mW', 'is_safe', 'type', 'current_actual', 
                       'optimization_path', 'gradients', 'iterations_used', 'V_supply',
                       'error', 'target_current']:
                continue  # Skip non-parameter fields
            
            if isinstance(mutated[key], (int, float)):
                # Log-scale mutation for large-range parameters
                if key in ['R', 'R_load', 'L_uH'] and mutated[key] > 0:
                    log_val = np.log10(max(mutated[key], 0.1))
                    log_val += np.random.randn() * mutation_strength
                    mutated[key] = 10 ** log_val
                else:
                    # Linear mutation for bounded parameters
                    mutated[key] *= (1 + np.random.randn() * mutation_strength)
        
        return mutated
    
    def crossover(self, parent1: Dict, parent2: Dict) -> Dict:
        """Combine two designs - genetic algorithm style"""
        child = {}
        
        param_keys = ['R', 'V_led', 'I_mA', 'R_load', 'V_out', 'duty', 'duty_cycle', 'L_uH']
        
        for key in param_keys:
            if key in parent1 and key in parent2:
                alpha = np.random.uniform(0.3, 0.7)
                child[key] = alpha * parent1[key] + (1 - alpha) * parent2[key]
            elif key in parent1:
                child[key] = parent1[key]
            elif key in parent2:
                child[key] = parent2[key]
        
        return child
    
    def latin_hypercube_init(self, n_samples: int, V_supply: float) -> List[Dict]:
        """Generate diverse initial designs using Latin Hypercube Sampling"""
        designs = []
        
        if self.circuit_type == 'led':
            R_samples = np.linspace(1, 5, n_samples)  # log10 scale
            V_samples = np.linspace(0.5, 12, n_samples)
            I_samples = np.linspace(-1, 3, n_samples)  # log10 scale
            
            np.random.shuffle(R_samples)
            np.random.shuffle(V_samples)
            np.random.shuffle(I_samples)
            
            for i in range(n_samples):
                designs.append({
                    'R': 10 ** R_samples[i],
                    'V_led': V_samples[i],
                    'I_mA': 10 ** I_samples[i]
                })
        
        elif self.circuit_type == 'regulator':
            R_samples = np.linspace(0, 4, n_samples)
            np.random.shuffle(R_samples)
            
            for i in range(n_samples):
                designs.append({'R_load': 10 ** R_samples[i], 'V_out': 5.0})
        
        else:  # buck
            duty_samples = np.linspace(0.05, 0.95, n_samples)
            L_samples = np.linspace(0, 4, n_samples)
            R_samples = np.linspace(0, 4, n_samples)
            
            np.random.shuffle(duty_samples)
            np.random.shuffle(L_samples)
            np.random.shuffle(R_samples)
            
            for i in range(n_samples):
                designs.append({
                    'duty': duty_samples[i],
                    'L_uH': 10 ** L_samples[i],
                    'R_load': 10 ** R_samples[i]
                })
        
        return designs


class ProgressiveOptimizer:
    """Ensures each generation improves on previous best - inspired by Noyron/NVIDIA"""
    
    def __init__(self, physics: CircuitPhysics, surrogate: MLSurrogate = None):
        self.physics = physics
        self.surrogate = surrogate
        self.mutator = None
        self.best_design = None
        self.best_efficiency = 0.0
        self.generation_history = []
        self.novelty_archive = []
    
    def set_circuit_type(self, circuit_type: str):
        self.mutator = CircuitMutator(circuit_type)
    
    def optimize_next(self, V_supply: float, circuit_type: str, goal: str,
                      n_mutations: int = 5, use_surrogate: bool = True) -> Dict:
        """Generate new design that attempts to beat previous best"""
        
        if self.mutator is None:
            self.set_circuit_type(circuit_type)
        
        candidates = []
        
        if self.best_design is not None:
            for _ in range(n_mutations):
                mutated = self.mutator.mutate(self.best_design, mutation_strength=0.2)
                candidates.append(mutated)
            
            if use_surrogate and self.surrogate and self.surrogate.is_trained:
                for _ in range(n_mutations):
                    suggested = self.surrogate.suggest_next_point(V_supply, n_candidates=50)
                    if suggested:
                        candidates.append(suggested)
            
            if len(self.novelty_archive) >= 2:
                for _ in range(2):
                    parent2 = np.random.choice(self.novelty_archive)
                    child = self.mutator.crossover(self.best_design, parent2)
                    candidates.append(child)
        else:
            candidates = self.mutator.latin_hypercube_init(n_mutations * 2, V_supply)
        
        best_candidate = None
        best_score = self.best_efficiency
        
        for candidate in candidates:
            result = self.physics.evaluate(V_supply, candidate, circuit_type)
            
            if result.get('is_safe', False) and result.get('efficiency', 0) > best_score:
                best_score = result['efficiency']
                best_candidate = {**result, **candidate}
        
        if best_candidate is not None:
            self.best_design = best_candidate
            self.best_efficiency = best_score
            self.generation_history.append({
                'generation': len(self.generation_history),
                'efficiency': best_score
            })
            
            if self._is_novel(best_candidate):
                self.novelty_archive.append(best_candidate)
                if len(self.novelty_archive) > 50:
                    self.novelty_archive.pop(0)
            
            logger.info(f"Progressive: New best efficiency = {best_score:.1f}%")
            return best_candidate
        
        return self._explore_novel_space(V_supply, circuit_type)
    
    def _is_novel(self, design: Dict, threshold: float = 0.1) -> bool:
        """Check if design is sufficiently different from archive"""
        if not self.novelty_archive:
            return True
        
        for archived in self.novelty_archive:
            distance = 0
            count = 0
            for key in ['R', 'V_led', 'I_mA', 'R_load', 'duty', 'L_uH']:
                if key in design and key in archived:
                    rel_diff = abs(design[key] - archived[key]) / (abs(archived[key]) + 1e-6)
                    distance += rel_diff
                    count += 1
            
            if count > 0 and distance / count < threshold:
                return False
        
        return True
    
    def _explore_novel_space(self, V_supply: float, circuit_type: str) -> Dict:
        """Aggressive exploration when no improvement found"""
        logger.info("Progressive: Exploring novel space...")
        
        candidates = self.mutator.latin_hypercube_init(20, V_supply)
        
        best_result = None
        best_eff = 0
        
        for candidate in candidates:
            result = self.physics.evaluate(V_supply, candidate, circuit_type)
            
            if result.get('is_safe', False):
                novelty_score = 1.0 if self._is_novel(candidate) else 0.5
                adjusted_eff = result['efficiency'] * novelty_score
                
                if adjusted_eff > best_eff:
                    best_eff = adjusted_eff
                    best_result = {**result, **candidate}
        
        if best_result:
            logger.info(f"Progressive: Novel design found with efficiency = {best_result.get('efficiency', 0):.1f}%")
            return best_result
        
        return {}
