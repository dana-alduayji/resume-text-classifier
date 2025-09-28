# Resume Text Classifier

A machine learning project that classifies resumes into different job categories using text processing and classification algorithms.

## Overview

This project implements a multi-class text classification system to categorize resumes into 25 different job roles. It compares two feature extraction approaches:
- TF-IDF vectorization 
- Dense embeddings using SentenceTransformers

## Dataset

The project uses the publicly available resume dataset from Kaggle:
- **Source**: [Resume Classification Dataset by dhainjeamita](https://www.kaggle.com/code/dhainjeamita/resume-classification)
- **Size**: 962 resume samples
- **Categories**: 25 different job categories (Data Science, Civil Engineer, DevOps Engineer, etc.)
- **Format**: CSV file with resume text and corresponding job categories

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install nltk scikit-learn sentence-transformers pandas numpy matplotlib seaborn
```

## Dependencies

- nltk>=3.7
- scikit-learn>=1.2.0
- sentence-transformers>=2.2.0
- pandas>=1.5.0
- numpy>=1.21.0
- matplotlib>=3.5.0
- seaborn>=0.11.0

## Methodology

### Text Preprocessing
- Remove non-alphanumeric characters using regex
- Apply Porter Stemming to reduce words to root forms
- Convert text to lowercase

### Feature Extraction Methods

1. **TF-IDF Approach**
   - Uses TfidfVectorizer with English stop words removal
   - Creates sparse feature vectors
   - Binary=False, use_idf=False, norm=None

2. **Dense Embeddings Approach**
   - Uses SentenceTransformer model "all-MiniLM-L6-v2"
   - Generates 384-dimensional dense embeddings
   - Captures semantic relationships between words

### Models Tested
- Random Forest Classifier (100 estimators)
- Gradient Boosting Classifier (100 estimators)

## Results

| Feature Method | Model | F1 Score (Macro) |
|---------------|-------|------------------|
| TF-IDF | Random Forest | 0.9797 |
| Dense Embeddings | Random Forest | 0.9845 |
| Dense Embeddings | Gradient Boosting | 0.9846 |

## Usage

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/resume-text-classifier.git
   cd resume-text-classifier
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset from Kaggle:
   - Visit: https://www.kaggle.com/code/dhainjeamita/resume-classification
   - Download the `hr_role_data.csv` file
   - Place it in the project directory

4. Run the Jupyter notebook:
   ```bash
   jupyter notebook ML_Exam_2_Text_Classifier.ipynb
   ```

5. Execute all cells sequentially to see the results

## File Structure

```
resume-text-classifier/
├── README.md
├── requirements.txt
├── Resume_Classifier.ipynb
├── hr_role_data.csv
└── results/
    └── RandomForest_confusion_matrix.png
    └── GradientBoosting_confusion_matrix.png
```

## Model Analysis

The confusion matrix and classification report reveal:
- Dense embeddings slightly outperform traditional TF-IDF features
- Both Random Forest and Gradient Boosting achieve similar high performance (~98.4% F1)
- The model successfully handles multi-class classification across all 25 categories
- Some job categories that share similar skill sets may be occasionally confused

## Key Findings

- **Dense embeddings capture semantic meaning** better than TF-IDF for resume classification
- **High performance across all models** indicates the preprocessing pipeline is effective
- **Stratified train-test split** ensures balanced evaluation across all job categories
- **Porter stemming** helps normalize different word forms to improve classification

## Future Improvements

- Experiment with different pre-trained embedding models (BERT, RoBERTa)
- Implement ensemble methods combining TF-IDF and dense embeddings
- Add hyperparameter tuning using GridSearchCV or RandomizedSearchCV
- Perform cross-validation for more robust performance estimates
- Add feature importance analysis to understand key classification factors
- Implement model explainability techniques (LIME, SHAP)

## Academic Context

This project was completed as part of a machine learning course examination, demonstrating:
- Text preprocessing and feature engineering skills
- Comparison of traditional vs. modern NLP approaches
- Proper model evaluation and performance metrics
- Understanding of multi-class classification challenges

## License

This project is for educational purposes. The dataset is publicly available on Kaggle under their terms of service.

## Acknowledgments

- Dataset provided by [dhainjeamita on Kaggle](https://www.kaggle.com/code/dhainjeamita/resume-classification)
- SentenceTransformers library for dense embeddings
- scikit-learn for machine learning algorithms