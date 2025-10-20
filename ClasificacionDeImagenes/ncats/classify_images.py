

import numpy as np
import matplotlib.pyplot as plt
import os
import shutil
from pathlib import Path

# Import the actual NeuralNetwork class from ncats
from ncats import NeuralNetwork

def classify_from_csv(csv_folder, output_folder='dataset/predict'):
    """
    Load images from CSV, classify them, and save to cat/nocat folders
    This uses the EXACT same data format as the training
    """
    
    # Check if model exists
    model_path = 'model_weights.npz'
    if not os.path.exists(model_path):
        print(f" Model file not found! Please run: python ncats.py")
        return
    
    # Create output directories
    cat_folder = os.path.join(output_folder, 'cat')
    nocat_folder = os.path.join(output_folder, 'nocat')
    os.makedirs(cat_folder, exist_ok=True)
    os.makedirs(nocat_folder, exist_ok=True)
    
    print("\n" + "="*60)
    print(" CAT IMAGE ORGANIZER")
    print("="*60)
    print(f"\n Loading data from: {csv_folder}")
    print(f" Saving images to: {output_folder}\n")
    
    # Load the trained model
    print("Loading trained model...")
    nn = NeuralNetwork(input_size=12288, hidden_size=128, output_size=1)
    nn.load_weights(model_path)
    
    # Load CSV data
    csv_filename = f'{os.path.basename(csv_folder)}_images.csv'
    csv_path = os.path.join(csv_folder, csv_filename)
    
    print(f" Reading {csv_path}...")
    try:
        data_flattened = np.loadtxt(csv_path, delimiter=',')
        print(f"✓ Loaded {data_flattened.shape[0]} images\n")
    except FileNotFoundError:
        print(f" Could not find {csv_path}")
        return
    
    # Normalize (same as training)
    data = data_flattened / 255.0
    data_img = data.reshape(-1, 64, 64, 3)
    
    # Classify each image
    cat_count = 0
    nocat_count = 0
    
    print(" Classifying images...")
    print("="*60)
    
    for index in range(data.shape[0]):
        img_data = data[index:index+1]
        
        # Predict using the TRAINED model
        prediction = nn.predict(img_data)
        is_cat = prediction[0][0] > 0.5
        
        # Save image to appropriate folder
        folder_name = os.path.basename(csv_folder)
        filename = f"{folder_name}_{index+1}.png"
        
        if is_cat:
            save_path = os.path.join(cat_folder, filename)
            plt.imsave(save_path, data_img[index])
            cat_count += 1
            print(f" #{index+1:3d} -> cat     ({prediction[0][0]:.3f})")
        else:
            save_path = os.path.join(nocat_folder, filename)
            plt.imsave(save_path, data_img[index])
            nocat_count += 1
            print(f" #{index+1:3d} -> nocat   ({prediction[0][0]:.3f})")
    
    print("="*60)
    print(f"\n Done!")
    print(f"   Cats: {cat_count}")
    print(f"    Not cats: {nocat_count}")
    print(f"   Total: {cat_count + nocat_count}")
    accuracy_percent = (cat_count / (cat_count + nocat_count)) * 100 if (cat_count + nocat_count) > 0 else 0
    print(f"    Cat percentage: {accuracy_percent:.1f}%")
    print(f"\nImages saved in:")
    print(f"   {cat_folder}")
    print(f"   {nocat_folder}")
    print("="*60 + "\n")


if __name__ == "__main__":
    print("\n Cat Image Organizer ")
    print("Uses your trained ncats model\n")
    
    print("Choose dataset:")
    print("1. Test data (50 images)")
    print("2. Train data (209 images)")
    
    choice = input("\nChoice (1-2): ").strip()
    
    if choice == '1':
        classify_from_csv('dataset/test')
    elif choice == '2':
        classify_from_csv('dataset/train')
    else:
        print("Invalid choice!")