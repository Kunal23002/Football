# Recommended Project Organization

To improve the project structure and maintainability, consider organizing files as follows:

## Current Structure
```
Football/
├── .git/
├── .gitignore
├── IMPLEMENTATION.md
├── README.md
├── requirements.txt
├── barca-valladolid-passline.ipynb
├── kmeans.ipynb
├── player_data.csv
├── test.txt
├── data/                    # Created (empty)
├── notebooks/               # Created (empty)
└── outputs/                 # Created (empty)
```

## Recommended Organization

### Step 1: Move Notebooks
```bash
mv kmeans.ipynb notebooks/
mv barca-valladolid-passline.ipynb notebooks/
```

### Step 2: Move Data Files
```bash
mv player_data.csv data/
```

### Step 3: Update Notebook Paths

**In `notebooks/kmeans.ipynb` (Cell 2):**
```python
# Old path
data = pd.read_csv("/Users/kunal/College/tdlNotebooks/Clustering/player_data.csv")

# New path (relative to notebook)
data = pd.read_csv("../data/player_data.csv")
```

**In `notebooks/barca-valladolid-passline.ipynb`:**
```python
# Update data loading path to use relative paths
data = pd.read_csv("../data/valladolidA.csv")  # when you add this file
```

### Step 4: Save Visualizations
Add this code at the end of visualization cells:

```python
# In kmeans.ipynb - after creating plots
plt.savefig('../outputs/player_clusters.png', dpi=300, bbox_inches='tight')
plt.savefig('../outputs/elbow_plot.png', dpi=300, bbox_inches='tight')

# In barca-valladolid-passline.ipynb
plt.savefig('../outputs/pass_network.png', dpi=300, bbox_inches='tight')
```

### Step 5: Clean Up
```bash
rm test.txt  # Remove temporary file
```

## Final Recommended Structure

```
Football/
├── data/                           # Raw datasets
│   ├── player_data.csv            # La Liga 2022/23 statistics
│   └── valladolidA.csv            # Match event data (when available)
│
├── notebooks/                      # Jupyter notebooks
│   ├── kmeans.ipynb               # Player clustering analysis
│   └── barca-valladolid-passline.ipynb  # Pass network visualization
│
├── outputs/                        # Generated visualizations and results
│   ├── player_clusters.png        # Cluster scatter plot
│   ├── elbow_plot.png            # Optimal k determination
│   └── pass_network.png          # Barcelona passing pattern
│
├── .git/                          # Git version control
├── .gitignore                     # Git ignore rules
├── IMPLEMENTATION.md              # Technical documentation
├── README.md                      # Project overview
└── requirements.txt               # Python dependencies
```

## Benefits of This Structure

1. **Clarity**: Clear separation between data, code, and outputs
2. **Portability**: Relative paths work on any machine
3. **Collaboration**: Standard structure familiar to data scientists
4. **Version Control**: Easy to track changes by category
5. **Scalability**: Simple to add new notebooks or datasets

## Optional: Create Python Modules

For reusable code, consider creating:

```
Football/
├── src/                           # Python modules (optional)
│   ├── __init__.py
│   ├── data_preprocessing.py      # Data loading and cleaning
│   ├── clustering.py              # K-Means utilities
│   └── visualization.py           # Plotting functions
```

Example `src/data_preprocessing.py`:
```python
import pandas as pd

def load_player_data(filepath='../data/player_data.csv'):
    """Load and return player statistics dataset."""
    return pd.read_csv(filepath)

def preprocess_features(data, features=['MOTM', 'Rating']):
    """Extract and clean features for clustering."""
    return data[features].fillna(0)
```

Then in notebooks:
```python
import sys
sys.path.append('../src')

from data_preprocessing import load_player_data, preprocess_features

data = load_player_data()
stats = preprocess_features(data)
```

## Implementation

To reorganize your project, run:

```bash
# Move files to recommended structure
mv kmeans.ipynb notebooks/
mv barca-valladolid-passline.ipynb notebooks/
mv player_data.csv data/
rm test.txt

# Update notebook paths (manual step)
# Open each notebook and update data loading paths to use relative paths
```

## Note

The folders `data/`, `notebooks/`, and `outputs/` have been created for you. You can move the files manually or use the commands above.
