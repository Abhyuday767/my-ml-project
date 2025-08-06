from sklearn.datasets import load_digits
import matplotlib.pyplot as plt
import os

# Load digits dataset (each image is 8x8 grayscale)
digits = load_digits()

# Folder to save images
output_folder = "sample_digits"
os.makedirs(output_folder, exist_ok=True)

# Save first 10 digit images
for idx in range(10):
    image = digits.images[idx]
    label = digits.target[idx]

    # Save as PNG
    plt.imsave(f"{output_folder}/digit_{label}_{idx}.png", image, cmap='gray')

print(f"Saved {len(os.listdir(output_folder))} images in '{output_folder}' folder.")
