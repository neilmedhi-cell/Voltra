import os
import joblib
import logging
from field_surge import MLSurrogate
from physics_engine import VoltraPhysics

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def train_voltra():
    # 1. Instantiate VoltraPhysics
    physics = VoltraPhysics()
    
    # Create models directory if it doesn't exist
    models_dir = 'models'
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        logger.info(f"Created directory: {models_dir}")

    scenarios = ['fuse', 'wire', 'fault']
    results = {}

    for scenario in scenarios:
        logger.info(f"--- Training Scenario: {scenario.upper()} ---")
        
        # 2. Generate 2000 samples per scenario
        dataset = physics.generate_dataset(scenario, n_samples=2000)
        logger.info(f"Generated {len(dataset)} samples for {scenario}")

        # 3. Train one MLSurrogate instance per scenario
        surrogate = MLSurrogate(scenario)
        success = surrogate.train(dataset)
        
        if success:
            # 4. Save trained models using joblib.dump
            model_path = os.path.join(models_dir, f"{scenario}_model.pkl")
            joblib.dump(surrogate, model_path)
            logger.info(f"Saved {scenario} model to {model_path}")
            
            # Store results for final print
            results[scenario] = {
                'size': surrogate.training_size,
                'best_score': surrogate.best_score
            }
        else:
            logger.error(f"Failed to train {scenario} surrogate")

    # 5. Print final training size and best score per scenario
    print("\n" + "="*40)
    print("VOLTRA TRAINING SUMMARY")
    print("="*40)
    for scenario in scenarios:
        if scenario in results:
            res = results[scenario]
            print(f"Scenario: {scenario:6} | Samples: {res['size']:4} | Best Score: {res['best_score']:.2f}")
        else:
            print(f"Scenario: {scenario:6} | FAILED TO TRAIN")
    print("="*40)

if __name__ == "__main__":
    train_voltra()
