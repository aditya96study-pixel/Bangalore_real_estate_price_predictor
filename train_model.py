import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


def train_and_save_model():
    print("Loading data...")
    # Load the dataset
    df = pd.read_csv('appartment_cleaned.csv')

    print("Cleaning data...")
    # Drop rows where the target variable (price) is missing
    df = df.dropna(subset=['price_value'])

    # Handle the Area column. We prioritize 'bulit_area' (matching CSV typo),
    # then 'super_bulit_area', then 'carpet_area' for missing values.
    df['Area'] = df['bulit_area'].fillna(df['super_bulit_area']).fillna(df['carpet_area'])

    # Drop rows where Area is still completely missing
    df = df.dropna(subset=['Area'])

    # Select final 5 features and target
    features = ['zone', 'Area', 'bhk_type', 'construction_status', 'luxury_category']
    target = 'price_value'

    X = df[features]
    y = df[target]

    # Handle missing categorical values by filling with the most frequent value (mode)
    for col in ['zone', 'construction_status', 'luxury_category']:
        X.loc[:, col] = X[col].fillna(X[col].mode()[0])

    # Handle missing numerical values (bhk_type)
    X.loc[:, 'bhk_type'] = X['bhk_type'].fillna(X['bhk_type'].median())

    print("Building pipeline...")
    # Define categorical columns for OneHotEncoding
    categorical_features = ['zone', 'construction_status', 'luxury_category']

    # Create a preprocessor column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    # Create the Random Forest pipeline
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training model...")
    model_pipeline.fit(X_train, y_train)

    score = model_pipeline.score(X_test, y_test)
    print(f"Model R^2 Score on test data: {score:.2f}")

    print("Saving model to 'apartment_model.pkl'...")
    joblib.dump(model_pipeline, 'apartment_model.pkl')
    print("Done!")


if __name__ == "__main__":
    train_and_save_model()