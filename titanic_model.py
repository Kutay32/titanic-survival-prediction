import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

def load_data():
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    return train_df, test_df

def preprocess_data(train_df, test_df):
    # Combine data for consistent preprocessing
    test_passenger_ids = test_df['PassengerId']
    
    # Add a dummy 'Survived' to test to combine them, or just combine and separate later
    test_df['Survived'] = -1
    combined = pd.concat([train_df, test_df], ignore_index=True)
    
    # Feature Engineering: Title
    combined['Title'] = combined['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    title_replacements = {
        'Lady': 'Rare', 'Countess':'Rare', 'Capt': 'Rare', 'Col': 'Rare',
        'Don': 'Rare', 'Dr': 'Rare', 'Major': 'Rare', 'Rev': 'Rare', 
        'Sir': 'Rare', 'Jonkheer': 'Rare', 'Dona': 'Rare',
        'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'
    }
    combined['Title'] = combined['Title'].replace(title_replacements)
    
    # Feature Engineering: Family Size
    combined['FamilySize'] = combined['SibSp'] + combined['Parch'] + 1
    combined['IsAlone'] = 1
    combined.loc[combined['FamilySize'] > 1, 'IsAlone'] = 0
    
    # Fill Missing Values
    combined['Age'] = combined['Age'].fillna(combined['Age'].median())
    combined['Fare'] = combined['Fare'].fillna(combined['Fare'].median())
    combined['Embarked'] = combined['Embarked'].fillna(combined['Embarked'].mode()[0])
    
    # Encoding Categorical Features
    label_enc = LabelEncoder()
    combined['Sex'] = label_enc.fit_transform(combined['Sex'])
    combined['Embarked'] = label_enc.fit_transform(combined['Embarked'])
    combined['Title'] = label_enc.fit_transform(combined['Title'].fillna('Unknown'))
    
    # Drop unused columns
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    combined.drop(columns=drop_cols, inplace=True)
    
    # Separate back into train and test
    train_processed = combined[combined['Survived'] != -1].copy()
    test_processed = combined[combined['Survived'] == -1].copy()
    
    test_processed.drop(columns=['Survived'], inplace=True)
    
    return train_processed, test_processed, test_passenger_ids

def main():
    print("Loading data...")
    train_df, test_df = load_data()
    
    print("Preprocessing data...")
    train_processed, test_processed, test_passenger_ids = preprocess_data(train_df, test_df)
    
    X_train = train_processed.drop(columns=['Survived'])
    y_train = train_processed['Survived']
    X_test = test_processed
    
    print("Training model...")
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    
    # Cross validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    model.fit(X_train, y_train)
    
    print("Predicting on test set...")
    predictions = model.predict(X_test)
    
    submission = pd.DataFrame({
        'PassengerId': test_passenger_ids,
        'Survived': predictions.astype(int)
    })
    
    submission.to_csv('submission.csv', index=False)
    print("Submission saved to 'submission.csv'")

if __name__ == '__main__':
    main()
