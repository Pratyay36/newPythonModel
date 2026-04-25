# predict_with_new_model.py
import joblib
import numpy as np
import pandas as pd

def load_all_models():
    """Load all trained models"""
    print("Loading models...")
    models = {}
    
    loss_types = {
        'insertion_loss': ['SDD21', 'SDD43'],
        'return_loss': ['SDD11', 'SDD22', 'SDD33', 'SDD44'],
        'lcl_loss': ['SDC11', 'SDC22', 'SDC33', 'SDC44'],
        'ltcl_loss': ['SDC12', 'SDC34'],
        'next_loss': ['SDD13'],
        'fext_loss': ['SDD14']
    }
    
    for loss_key, columns in loss_types.items():
        try:
            model = joblib.load(f'{loss_key}_model.pkl')
            scaler = joblib.load(f'{loss_key}_scaler.pkl')
            models[loss_key] = {
                'model': model,
                'scaler': scaler,
                'columns': columns,
                'name': loss_key.replace('_', ' ').title()
            }
            print(f"✓ Loaded {loss_key}")
        except FileNotFoundError:
            print(f"❌ Could not load {loss_key}")
            return None
    
    return models

def predict_all(models, pitch, frequency):
    """Make predictions for all loss types"""
    X_new = np.array([[pitch, frequency]])
    results = {}
    
    for loss_key, model_info in models.items():
        X_scaled = model_info['scaler'].transform(X_new)
        prediction = model_info['model'].predict(X_scaled)[0]
        
        # Store results with column names
        if len(model_info['columns']) == 1:
            results[model_info['columns'][0]] = prediction.item()
        else:
            for i, col in enumerate(model_info['columns']):
                results[col] = prediction[i]
    
    return results

def main():
    print("="*60)
    print("LOSS PREDICTION TOOL - UPDATED VERSION")
    print("="*60)
    
    # Load models
    models = load_all_models()
    if models is None:
        return
    
    while True:
        print("\n" + "="*60)
        print("OPTIONS:")
        print("1. Make single prediction")
        print("2. Batch predictions from CSV")
        print("3. Exit")
        
        choice = input("\nEnter choice (1/2/3): ")
        
        if choice == '1':
            try:
                pitch = float(input("Enter Pitch (e.g., 3.3): "))
                freq = float(input("Enter Frequency (e.g., 0.005): "))
                
                results = predict_all(models, pitch, freq)
                
                print(f"\n📊 PREDICTIONS for Pitch={pitch}, Frequency={freq}")
                print("="*50)
                print(f"📈 Insertion Loss: SDD21={results['SDD21']:.4f}, SDD43={results['SDD43']:.4f}")
                print(f"📉 Return Loss: SDD11={results['SDD11']:.4f}, SDD22={results['SDD22']:.4f}, SDD33={results['SDD33']:.4f}, SDD44={results['SDD44']:.4f}")
                print(f"🔄 LCL Loss: SDC11={results['SDC11']:.4f}, SDC22={results['SDC22']:.4f}, SDC33={results['SDC33']:.4f}, SDC44={results['SDC44']:.4f}")
                print(f"⚡ LTCL Loss: SDC12={results['SDC12']:.4f}, SDC34={results['SDC34']:.4f}")
                print(f"🔀 NEXT Loss: SDD13={results['SDD13']:.4f}")
                print(f"📡 FEXT Loss: SDD14={results['SDD14']:.4f}")
                
            except ValueError:
                print("❌ Invalid input!")
                
        elif choice == '2':
            csv_file = input("Enter CSV filename (with 'pitch' and 'frequency' columns): ")
            try:
                df = pd.read_csv(csv_file)
                predictions = []
                
                for _, row in df.iterrows():
                    results = predict_all(models, row['pitch'], row['frequency'])
                    results['pitch'] = row['pitch']
                    results['frequency'] = row['frequency']
                    predictions.append(results)
                
                result_df = pd.DataFrame(predictions)
                output_file = csv_file.replace('.csv', '_predictions.csv')
                result_df.to_csv(output_file, index=False)
                print(f"\n✅ Predictions saved to {output_file}")
                print("\nFirst few predictions:")
                print(result_df.head())
                
            except FileNotFoundError:
                print(f"❌ File {csv_file} not found!")
            except Exception as e:
                print(f"❌ Error: {e}")
                
        elif choice == '3':
            print("\n👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice!")

if __name__ == "__main__":
    main()