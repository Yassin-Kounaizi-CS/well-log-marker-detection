import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


"""
df = pd.read_csv("Welllog.csv")
df = df.set_index("DS_INDEX")
df_plot=df[1000:1500:1]
# Downsample by factor 5
df_down = df.iloc[1000:1500:20]

plt.figure(figsize=(8,5))

# Original curve
plt.plot(df_plot.index, df_plot["GR_CLEAN"], label="Original", alpha=0.6)

# Downsampled curve
plt.plot(df_down.index, df_down["GR_CLEAN"], label="Downsampled ×5", linewidth=2)

plt.title("Gamma Ray (GR_CLEAN): Original vs Downsampled ×5")
plt.xlabel("Depth")
plt.ylabel("API")
plt.legend()
plt.gca().invert_xaxis()  # optional if depth increases downward
plt.show()

"""

df = pd.read_csv("Welllog.csv").set_index("DS_INDEX")
"""
# 1. Spacing between consecutive depth samples
spacing = df.index.to_series().diff()

# 2. Summary statistics
print(spacing.describe())

# 3. Histogram
plt.hist(spacing.dropna(), bins=30, edgecolor='black')
plt.title("Depth Sampling Spacing")
plt.xlabel("Spacing (depth units)")
plt.ylabel("Frequency")
plt.show()
"""
"""
# 1. Average spacing
avg_dz = df.index.to_series().diff().mean()

# 2. New regular grid
z_min, z_max = df.index.min(), df.index.max()
regular_grid = np.arange(z_min, z_max + avg_dz, avg_dz)

# 3. Reindex onto the regular grid
df_reg = df.reindex(regular_grid)

# Count missing values created by reindexing
missing_count = df_reg.isna().sum()
print(missing_count)
"""

# Copie du dataframe
df_irreg = df.copy()

n = len(df_irreg)

# Pourcentage total supprimé (ex: 8%)
remove_fraction = 0.08
block_size = int((remove_fraction / 2) * n)  # deux blocs de 4%

# Positions de départ des blocs
start1 = int(0.25 * n)
start2 = int(0.65 * n)

# Création du masque booléen (True = garder, False = supprimer)
mask = np.ones(n, dtype=bool)

mask[start1:start1 + block_size] = False
mask[start2:start2 + block_size] = False

# Application du masque
df_irreg = df_irreg.iloc[mask]

# Recalcul du spacing
spacing_original = df.index.to_series().diff()
spacing_irreg = df_irreg.index.to_series().diff()

# Comparaison statistique
print("Original spacing:")
print(spacing_original.describe())

print("\nIrregular spacing:")
print(spacing_irreg.describe())

# Histogramme du spacing irrégulier
plt.hist(spacing_irreg.dropna(), bins=30, edgecolor='black')
plt.title("Spacing After Artificial Irregular Sampling")
plt.xlabel("Spacing")
plt.ylabel("Frequency")
plt.yscale("log")
plt.show()


# 1. Interpolation linéaire
df_interp = df_irreg.interpolate(method="linear")

# 2. Choisir une zone contenant un bloc manquant
# (on reprend le premier bloc supprimé)
zoom_start = df.index[start1 - 50]
zoom_end = df.index[start1 + block_size + 50]

# Extraire les zones
original_zoom = df.loc[zoom_start:zoom_end]
irreg_zoom = df_irreg.loc[zoom_start:zoom_end]
interp_zoom = df_interp.loc[zoom_start:zoom_end]

# 3. Comparaison graphique
plt.figure(figsize=(8,5))

plt.plot(original_zoom.index, original_zoom["GR_CLEAN"],
         label="Original", alpha=0.6)

plt.plot(irreg_zoom.index, irreg_zoom["GR_CLEAN"],
         label="With Missing Block", linestyle="--")

plt.plot(interp_zoom.index, interp_zoom["GR_CLEAN"],
         label="Interpolated (Linear)", linewidth=2)

plt.title("Interpolation Effect on GR_CLEAN")
plt.xlabel("Depth")
plt.ylabel("API")
plt.legend()
plt.gca().invert_xaxis()
plt.show()