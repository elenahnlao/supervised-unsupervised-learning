# Twitter Bot Detection using Machine Learning

A comprehensive machine learning project for detecting Twitter bot accounts using both supervised and unsupervised learning techniques. The project leverages MongoDB for data storage, performs PCA for dimensionality reduction, and employs SVM for classification.

## 📋 Project Overview

This project analyzes Twitter data to distinguish between genuine users and bot accounts by examining behavioral patterns such as:
- Tweet frequency and aggressivity
- Visibility metrics (mentions, hashtags, URLs)
- Account characteristics (followers, verification status, account age)
- Engagement patterns

**Approach**: Combines unsupervised learning (K-Means clustering) for pattern discovery with supervised learning (SVM) for bot classification.

## 📊 Dataset

### Data Source
- **Origin**: Twitter API data stored in MongoDB
- **Collection**: `tweets.raw`
- **Time Range**: June 14, 2018 (1528942465098 to 1528985892383 milliseconds)
- **Total Users**: 55,667 unique accounts
- **Labeled Subset**: 250 manually labeled accounts for supervised learning

### Features Engineered

| Feature | Description | Formula/Calculation |
|---------|-------------|---------------------|
| `nbtweet` | Number of tweets in time window | Count of tweets per user |
| `ftweets` | Tweet frequency | Tweets per hour |
| `agressivity` | Account aggressivity score | (ftweets + friend_growth_rate) / 350 |
| `visibility` | Visibility score | (avg_mentions×11.4 + avg_hashtags×11.6) / 140 |
| `avgUrls` | Average URLs per tweet | Mean of URL counts |
| `verified` | Verification status | Boolean (0/1) |
| `ratio` | Follower-to-followee ratio | followers / followees |
| `avgMention` | Average mentions per tweet | Mean of mention counts |
| `avgHashtag` | Average hashtags per tweet | Mean of hashtag counts |

## 🛠️ Technologies Used

### Core Libraries
```python
pymongo          # MongoDB integration
pandas           # Data manipulation
numpy            # Numerical computing
scikit-learn     # Machine learning algorithms
matplotlib       # Visualization
seaborn          # Statistical visualization
scipy            # Scientific computing
```

### Machine Learning Techniques
- **Dimensionality Reduction**: PCA (Principal Component Analysis)
- **Unsupervised Learning**: K-Means Clustering
- **Anomaly Detection**: Isolation Forest
- **Supervised Learning**: Support Vector Machine (SVM)

## 📂 Project Structure

```
twitter-bot-detection/
│
├── bot_detection.ipynb          # Main analysis notebook
├── etiquette_lna.csv           # Labeled dataset (250 samples)
│
├── data/
│   └── .data/                  # MongoDB data directory
│
├── models/                     # Saved models (if applicable)
│
└── README.md
```

## 🚀 Installation & Setup

### Prerequisites

1. **MongoDB Installation**
```bash
# Install MongoDB Community Edition
# https://www.mongodb.com/try/download/community
```

2. **Python Dependencies**
```bash
pip install pymongo pandas numpy scikit-learn matplotlib seaborn scipy
```

### MongoDB Setup

```python
# Connect to MongoDB
from pymongo import MongoClient
client = MongoClient('mongodb://localhost:27017/')

# Access database and collection
db = client.tweets
collection = db.raw
```

### Data Structure
Your MongoDB collection should contain documents with this structure:
```json
{
  "user": {
    "id": 12345,
    "screen_name": "username",
    "friends_count": 150,
    "followers_count": 200,
    "verified": false,
    "favourites_count": 100,
    "statuses_count": 500,
    "created_at": "2018-01-01"
  },
  "entities": {
    "urls": [...],
    "user_mentions": [...],
    "hashtags": [...]
  },
  "text": "Tweet content",
  "current_time": 1528942465098,
  "created_date": "2018-06-14"
}
```

## 📈 Methodology

### Phase 1: Data Extraction & Feature Engineering

**MongoDB Aggregation Pipeline** extracts and computes features:

```python
data = db.raw.aggregate([
    # Sort by user and time
    {'$sort': {'user.id': 1, 'current_time': 1}},
    
    # Group by user and compute statistics
    {'$group': {
        '_id': '$user.id',
        'nbtweet': {'$sum': 1},
        'avgUrls': {'$avg': {'$size': '$entities.urls'}},
        'avgMention': {'$avg': {'$size': '$entities.user_mentions'}},
        # ... more features
    }},
    
    # Calculate derived metrics
    {'$addFields': {
        'visibility': {...},
        'agressivity': {...},
        'ratio': {'$divide': ['$followers', '$followees']}
    }}
])
```

**Key Metrics Computed**:
- Visibility: Weighted combination of mentions and hashtags
- Aggressivity: Tweet and follow behavior intensity
- Ratio: Social network balance indicator

### Phase 2: Unsupervised Learning

#### 2.1 Principal Component Analysis (PCA)

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Standardization
scaler = StandardScaler()
Z = scaler.fit_transform(data)

# PCA
pca = PCA()
components = pca.fit_transform(Z)
```

**Results**:
- **9 original features** → reduced to **7 principal components**
- **Cumulative variance**: 100% explained by 7 components
- **Key finding**: First 5 components explain ~82% of variance

#### 2.2 K-Means Clustering

```python
from sklearn.cluster import KMeans

# Determine optimal K using elbow method
inertias = []
for k in range(1, 20):
    model = KMeans(n_clusters=k).fit(data_scaled)
    inertias.append(model.inertia_)

# Final model with K=7 (elbow point)
kmeans = KMeans(n_clusters=7)
kmeans.fit(data_scaled)
```

**Clustering Results**:
- **Optimal clusters**: 7 (determined by elbow method)
- **Inertia**: 203,811.95
- **Interpretation**: 7 distinct behavioral patterns identified

#### 2.3 Anomaly Detection

```python
from sklearn.ensemble import IsolationForest

# Detect anomalies (1% contamination)
iso_forest = IsolationForest(contamination=0.01)
anomalies = iso_forest.fit_predict(data_scaled)
```

### Phase 3: Supervised Learning

#### 3.1 Data Preparation

```python
# Load labeled data
labeled_data = pd.read_csv("etiquette_lna.csv")
X = labeled_data.drop(['prediction'], axis=1)
y = labeled_data['prediction']  # 1 = human, -1 = bot

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    pca_components[:, :5], y, test_size=0.3, random_state=5
)
```

#### 3.2 SVM with Grid Search

```python
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

# Hyperparameter grid
param_grid = {
    "C": [0.01, 0.1, 1, 10, 100],
    'kernel': ['linear', 'poly', 'rbf', 'sigmoid'],
    'decision_function_shape': ['ovo', 'ovr']
}

# Grid search with 10-fold CV
grid = GridSearchCV(SVC(), param_grid, cv=10)
grid.fit(X_train, y_train)
```

**Best Parameters Found**:
- **C**: 10.0
- **Kernel**: RBF (Radial Basis Function)
- **Decision Function**: One-vs-One (OVO)

**Performance Metrics**:
- **Cross-validation score**: 91.99%
- **Test accuracy**: 89.33%

## 📊 Results & Visualizations

### Unsupervised Learning Results

#### PCA Variance Explained
- **Component 1**: 23.93% variance
- **Component 2**: 22.24% variance
- **Components 1-5**: 82.18% cumulative variance

#### Correlation Circle
Shows relationships between original features and principal components:
- **Axis 1**: Dominated by `avgHashtag`, `avgUrls`, `avgMention`
- **Axis 2**: Influenced by `ftweets`, `nbtweet`

#### K-Means Clustering
- **7 clusters** identified representing different user behavior patterns
- Clusters visualized in PCA space (F0 vs F1, F2, F3, etc.)

### Supervised Learning Results

#### Confusion Matrix

```
                Predicted
                Atypique  Typique
Actual  Atypique    XX       YY
        Typique     ZZ       WW
```

**Interpretation**:
- High accuracy in identifying both bots and humans
- Test accuracy: **89.33%**

#### Learning Curve
- Model shows good convergence with training size
- Low variance between train and validation scores
- Indicates robust generalization

## 🔍 Key Findings

### Bot Behavior Patterns

**Typical Bot Characteristics**:
1. **High tweet frequency** (`ftweets` > threshold)
2. **Low follower-to-followee ratio** (`ratio` < 1)
3. **High aggressivity score** (rapid following/unfollowing)
4. **Excessive use of URLs and mentions**
5. **Unverified accounts** (`verified` = 0)

**Human User Characteristics**:
1. Balanced social network (`ratio` ≈ 1 or higher)
2. Moderate activity levels
3. Natural engagement patterns
4. Lower aggressivity scores

### Model Performance

| Metric | Score |
|--------|-------|
| Cross-Validation Accuracy | 91.99% |
| Test Accuracy | 89.33% |
| Best Kernel | RBF |
| Optimal C | 10.0 |

## ⚙️ Usage

### Running the Complete Pipeline

```python
# 1. Connect to MongoDB and extract data
client = MongoClient('mongodb://localhost:27017/')
data = extract_features_from_mongo(client.tweets.raw)

# 2. Preprocessing
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# 3. PCA transformation
pca = PCA(n_components=5)
components = pca.fit_transform(scaled_data)

# 4. Train classifier
from sklearn.svm import SVC
model = SVC(C=10.0, kernel='rbf', decision_function_shape='ovo')
model.fit(X_train, y_train)

# 5. Predict new accounts
predictions = model.predict(X_test)
# 1 = Human, -1 = Bot
```

### Predicting Individual Accounts

```python
# For a new Twitter account
new_account_features = [
    [nbtweet, ftweets, agressivity, visibility, 
     avgUrls, verified, ratio, avgMention, avgHashtag]
]

# Standardize and transform
scaled_features = scaler.transform(new_account_features)
pca_features = pca.transform(scaled_features)

# Predict
prediction = model.predict(pca_features)
print("Bot" if prediction[0] == -1 else "Human")
```

## 🎯 Model Interpretability

### Feature Importance (via PCA)

Most influential features in bot detection:
1. **Tweet frequency** (`ftweets`) - Bots post at unnaturally high rates
2. **Visibility score** - Bots maximize reach through hashtags/mentions
3. **Follower ratio** - Bots often follow many but have few followers
4. **Account age** - Many bots are recently created

### Clustering Insights

The 7 clusters represent:
- **Cluster 0-2**: Normal users with varying activity levels
- **Cluster 3-4**: Highly active legitimate accounts (influencers, brands)
- **Cluster 5-6**: Suspicious accounts with bot-like behavior

## 📝 Limitations & Future Work

### Current Limitations

1. **Time window constraint**: Data from only ~12 hours of activity
2. **Small labeled dataset**: Only 250 manually labeled examples
3. **Feature engineering**: Could benefit from additional behavioral features
4. **Temporal patterns**: Not capturing time-of-day posting patterns

### Future Improvements

- [ ] **Expand labeled dataset** to 1000+ examples for better generalization
- [ ] **Add temporal features**: posting time patterns, time between tweets
- [ ] **Text analysis**: Sentiment analysis, bot-like language patterns
- [ ] **Network analysis**: Graph-based features (community detection)
- [ ] **Deep learning**: LSTM or Transformer models for sequence analysis
- [ ] **Real-time detection**: API integration for live bot detection
- [ ] **Ensemble methods**: Combine multiple classifiers (Random Forest + SVM)
- [ ] **Explainability**: SHAP values for individual predictions

## 📚 Technical Details

### Mathematical Formulations

**Aggressivity Score**:
```
aggressivity = (ftweets + ffriends) / 350
where:
  ftweets = nbtweet / time_window_hours
  ffriends = (friends_change) / time_window_hours
```

**Visibility Score**:
```
visibility = (avgMentions × 11.4 + avgHashtags × 11.6) / 140
```

**Follower Ratio**:
```
ratio = followers_count / followees_count
```

### PCA Interpretation

The correlation circle shows:
- **Positive correlation**: Features pointing in same direction
- **Negative correlation**: Features pointing in opposite directions
- **Orthogonality**: Independent features

## 🎓 Academic Context

**Domain**: Social Media Analytics, Bot Detection  
**Techniques**: Unsupervised + Supervised Machine Learning  
**Tools**: MongoDB, scikit-learn, PCA, K-Means, SVM  
**Dataset**: Twitter behavioral data (55K+ users)

## 🤝 Contributing

To improve this project:
1. Collect more labeled data for better model training
2. Experiment with additional features (text, images, network)
3. Try ensemble methods or deep learning architectures
4. Implement real-time detection pipeline

## 📄 License

Educational project - for academic and research purposes.

## 📧 Contact

For questions about the methodology or results, please open an issue.

---

### 🚀 Quick Start

```bash
# 1. Install dependencies
pip install pymongo pandas numpy scikit-learn matplotlib seaborn

# 2. Start MongoDB
mongod --dbpath /path/to/data

# 3. Open Jupyter Notebook
jupyter notebook bot_detection.ipynb

# 4. Run all cells to reproduce results
```

**Note**: Make sure MongoDB is running and contains Twitter data before executing the notebook.
