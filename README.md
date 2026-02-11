# Football Analytics: ML-Powered Player Performance Analysis

A data science project applying machine learning techniques to analyze football player performance and team tactical patterns. This project demonstrates end-to-end data analysis including player clustering for recruitment insights and pass network visualization for tactical analysis.

## Project Overview

This project combines unsupervised learning and sports analytics to provide actionable insights for:
- **Player Recruitment**: Identifying player segments based on performance metrics
- **Performance Evaluation**: Quantitative analysis of player contributions
- **Tactical Analysis**: Understanding team passing patterns and spatial dynamics

## Key Features

### 1. Player Performance Clustering
- **K-Means clustering** to segment 542 La Liga players into performance groups
- Analysis based on **Man of the Match (MOTM)** awards and **overall ratings**
- Optimal cluster determination using the **Elbow Method**
- Identifies star performers, consistent contributors, and developmental prospects

### 2. Pass Network Analysis
- Visualization of team passing patterns using match event data
- Spatial analysis on football pitch coordinates
- Network construction showing player interactions
- Case study: Barcelona vs Real Valladolid (2018)

## Dataset

**Primary Dataset**: `player_data.csv`
- **Source**: Kaggle - La Liga Player Statistics 2022/23
- **Size**: 542 player records
- **Features** (15 columns):
  - Player Name, Team, Age, Position
  - App (Appearances), MinP (Minutes Played)
  - Goals, Assists, YC (Yellow Cards), RC (Red Cards)
  - SPG (Shots Per Game), PS% (Pass Success Rate)
  - AW (Aerials Won), MOTM (Man of the Match)
  - Rating (Overall Performance Rating)

**Secondary Dataset**: Match event data for tactical analysis

## Technologies Used

**Core Stack**:
- **Python 3.10+**: Primary programming language
- **pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **scikit-learn**: Machine learning (K-Means, MinMaxScaler)
- **matplotlib**: Data visualization
- **mplsoccer**: Specialized football pitch visualizations

**Environment**:
- Jupyter Notebook for interactive analysis

## Project Structure

```
Football/
├── data/                          # Dataset directory (recommended)
│   └── player_data.csv           # La Liga player statistics
├── notebooks/                     # Analysis notebooks (recommended)
│   ├── kmeans.ipynb              # Player clustering analysis
│   └── barca-valladolid-passline.ipynb  # Pass network visualization
├── outputs/                       # Generated visualizations (recommended)
├── README.md                      # Project documentation
├── IMPLEMENTATION.md              # Technical implementation details
├── requirements.txt               # Python dependencies
└── .gitignore                    # Git ignore rules
```

## Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Football
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook
   ```

## Usage

### Running the Player Clustering Analysis

1. Open `kmeans.ipynb` in Jupyter Notebook
2. Update the data path if needed (line 21):
   ```python
   data = pd.read_csv("player_data.csv")  # Or your path
   ```
3. Run all cells to:
   - Load and preprocess the dataset
   - Perform K-Means clustering (k=4)
   - Visualize player segments
   - Generate elbow plot for cluster optimization

### Running the Pass Network Analysis

1. Open `barca-valladolid-passline.ipynb`
2. Ensure match event data is available
3. Execute cells to generate pass network visualizations

## Key Results

### Player Clustering Insights
- **4 distinct player segments** identified through K-Means clustering
- Cluster centers visualized on MOTM vs Rating scatter plot
- Elbow method confirms k=4 as optimal cluster count
- Enables data-driven player comparison and recruitment decisions

### Pass Network Findings
- Spatial passing patterns reveal team tactical structure
- Identifies key playmakers and passing connections
- Provides objective metrics for tactical evaluation

## Methodological Highlights

**Data Preprocessing**:
- Missing value imputation (fillna with 0)
- Feature selection based on performance indicators
- Optional normalization using MinMaxScaler

**Machine Learning**:
- Unsupervised learning approach (K-Means)
- Cluster validation via Elbow Method
- Iterative model tuning (max_iter=1000)

**Visualization**:
- Scatter plots with cluster centers
- Custom matplotlib styling
- Specialized football pitch overlays (mplsoccer)

## Future Enhancements

- [ ] **Expand feature set**: Include additional metrics (defensive stats, progressive passes)
- [ ] **Time-series analysis**: Track player development across seasons
- [ ] **Predictive modeling**: Expected goals (xG), player value prediction
- [ ] **Interactive dashboards**: Plotly/Dash for dynamic exploration
- [ ] **Database integration**: PostgreSQL for scalable data management
- [ ] **Advanced clustering**: DBSCAN, hierarchical clustering comparison
- [ ] **Tactical metrics**: Pressing intensity, spatial control analysis

## Skills Demonstrated

- Machine Learning (Unsupervised Learning)
- Statistical Analysis & Data Visualization
- Sports Analytics Domain Knowledge
- Python Programming & Data Engineering
- Jupyter Notebook Workflow
- Git Version Control

## Reproducibility

To ensure reproducible results:
1. Use the provided `requirements.txt` for consistent dependencies
2. Set random seeds in scikit-learn (add `random_state=42` to KMeans)
3. Document data preprocessing steps
4. Version control datasets and notebooks

## Recommended Project Organization

For better maintainability:
1. Move notebooks to `notebooks/` directory
2. Store datasets in `data/` directory
3. Save visualizations to `outputs/` directory
4. Create modular Python scripts (`.py`) for reusable functions

## Contributing

This is a personal portfolio project. Feedback and suggestions are welcome through:
- GitHub issues for bug reports
- Pull requests for improvements

## References

- **Data Source**: [Kaggle - La Liga Player Statistics 2022/23](https://www.kaggle.com/)
- **mplsoccer Documentation**: [mplsoccer.readthedocs.io](https://mplsoccer.readthedocs.io/)
- **scikit-learn K-Means**: [scikit-learn.org](https://scikit-learn.org/stable/modules/clustering.html#k-means)

## Contact

For questions or collaboration inquiries, please open an issue in this repository.

---

**Note**: This project is developed for educational and portfolio purposes. All data is sourced from publicly available datasets on Kaggle.
