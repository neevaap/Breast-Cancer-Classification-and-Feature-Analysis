# Breast Cancer Classification and Cellular Feature Analysis

**Author:** Shivani Yeshwant Parab  
**Institution:** Boston University  
**Course:** CS 677  
**Year:** 2023  
**Project Type:** Independent Academic Research

## Project Overview

This project investigates whether cellular and morphological characteristics can be used to distinguish benign from malignant breast tumours through machine learning.

My interest in this project went beyond classification accuracy. I wanted to understand which cellular characteristics influenced model predictions, whether different models agreed on their importance and how these findings could be interpreted.

A correct prediction is valuable, but understanding why a model makes that prediction becomes particularly important when working with healthcare data.

## Research Questions

- Can cellular characteristics distinguish benign from malignant breast tumours?
- How do different classification models perform on the same dataset?
- Which cellular characteristics contribute most to classification?
- Do different models identify similar characteristics as important?
- What are the limitations of relying solely on classification accuracy?

## Dataset

The coursework dataset contains 699 observations and nine cellular characteristics used for classification, alongside an identifier and a diagnostic label.

The attributes include:

| Feature | Description |
|---|---|
| Clump Thickness | Thickness of cellular clusters |
| Uniformity of Cell Size | Variation in cell size |
| Uniformity of Cell Shape | Variation in cell shape |
| Marginal Adhesion | Adhesion characteristics of cells |
| Single Epithelial Cell Size | Size of individual epithelial cells |
| Bare Nuclei | Presence of exposed nuclei |
| Bland Chromatin | Nuclear chromatin characteristics |
| Normal Nucleoli | Nucleolar characteristics |
| Mitoses | Indicators of cellular division |

The original diagnostic labels were converted into binary classes representing benign and malignant tumours.

## Research Methodology

The project involved data preparation, exploratory analysis, classification modelling, comparative evaluation and interpretation of cellular feature importance.

An 80:20 training and testing split was used in the original experiments.

### Classification Models

- k-Nearest Neighbours (KNN)
- Logistic Regression
- Random Forest
- Linear Support Vector Machine (SVM)
- Non-linear Support Vector Machine (RBF kernel)
- XGBoost – exploratory implementation

### Model Evaluation

Models were examined using:

- Classification accuracy
- Precision
- Recall
- F1 score
- Confusion matrices
- Feature importance
- Feature coefficients
- Correlation analysis

## Experimental Results

The following results were reported in the original academic presentation.

| Model | Reported Test Accuracy |
|---|---:|
| KNN (k = 3) | 96.43% |
| Linear SVM | 96.43% |
| Random Forest | Approximately 96% |
| Kernel SVM (C = 100) | 92.14% |

These results reflect the original coursework experiments and have not been independently validated.

## Feature Importance and Model Interpretation

An important part of this project was investigating which cellular characteristics influenced classification.

I compared correlation analysis, logistic regression coefficients, Random Forest feature importance and linear SVM coefficients to understand how different methods represented the importance of individual features.

Uniformity of cell shape emerged as an important characteristic across several analyses. Other characteristics, including clump thickness, cell size and bare nuclei, showed varying degrees of importance depending on the method used.

The differences between these findings were particularly interesting because they demonstrated that feature importance is not necessarily independent of the model used to calculate it.

## Technologies

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- XGBoost

## Repository Structure

- `src/` – Python implementation of classification experiments.
- `data/` – Coursework dataset or instructions for obtaining it.
- `reports/` – Original academic research presentation.
- `visualisations/` – Model evaluation and feature importance plots.
- `presentation/` – Supporting presentation materials.

## Research Reflection

This project changed the way I approached predictive modelling. Rather than focusing exclusively on achieving the highest accuracy, I became increasingly interested in understanding which characteristics influenced predictions and why different models sometimes reached different conclusions.

It also encouraged me to think more carefully about the relationship between prediction, interpretation and responsible decision-making.

These questions continue to influence my research interests, particularly my independent research initiative, SIGNALS, which explores how meaningful patterns can be identified and interpreted across complex systems.

## Limitations and Future Work

The original experiments were conducted as part of academic coursework.

Further work would include:

- Verifying the provenance and preprocessing of the coursework dataset.
- Removing identifier variables consistently across all models.
- Using stratified cross-validation for model comparison.
- Selecting hyperparameters using validation data rather than training accuracy.
- Examining false-negative predictions more closely.
- Evaluating model reliability on independent datasets.
- Exploring additional model interpretation techniques.

The project is intended for educational and research purposes only. It is not a clinically validated diagnostic tool and should not be used for medical decision-making.

## Author

Shivani Yeshwant Parab

MS in Applied Data Analytics – Boston University

Research interests: Machine Learning, Pattern Recognition, Computational Research and Human-Centred Intelligence.

Portfolio: https://shivaniparabb.lovable.app
