"""Quick smoke test for field_surge.py"""
from field_surge import MLSurrogate, ProgressiveOptimizer, SmartGradientOptimizer, ScenarioEncoder
from physics_engine import VoltraPhysics

physics = VoltraPhysics()

# Test MLSurrogate training for each scenario
for st in ['fuse', 'wire', 'fault']:
    s = MLSurrogate(st)
    data = physics.generate_dataset(st, n_samples=50)
    ok = s.train(data)
    print(f"[MLSurrogate] {st}: trained={ok}, size={s.training_size}, best_score={s.best_score:.1f}")
    
    if ok:
        pred, unc = s.predict(data[0])
        print(f"  predict => score={pred:.1f}, uncertainty={unc:.1f}")
        imp = s.get_feature_importance()
        print(f"  feature importance keys: {list(imp.keys())}")
        sugg = s.suggest_next_point(n_candidates=10)
        print(f"  suggested next point keys: {list(sugg.keys())}")

# Test ScenarioEncoder
for st in ['fuse', 'wire', 'fault']:
    data = physics.generate_dataset(st, n_samples=5)
    if data:
        vec = ScenarioEncoder.encode(data[0], st)
        print(f"[ScenarioEncoder] {st}: vector shape={vec.shape}")

# Test ProgressiveOptimizer
prog = ProgressiveOptimizer(physics)
prog.set_scenario_type('fuse')
result = prog.optimize_next('fuse', 'score', n_mutations=3, use_surrogate=False)
print(f"[ProgressiveOptimizer] fuse result score={result.get('score', 'N/A')}")

# Test SmartGradientOptimizer
opt = SmartGradientOptimizer(physics)
result = opt.optimize('fuse', 'score', learning_rate=0.5, max_iter=20, design_id=0)
print(f"[SmartGradientOptimizer] fuse result score={result.get('score', 'N/A')}, iters={result.get('iterations_used', 'N/A')}")

print("\n=== ALL TESTS PASSED ===")
