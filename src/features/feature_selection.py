from sklearn.feature_selection import SelectKBest, f_classif
import pandas as pd

def select_features(X, y, k=10):
    """
    Select the top k features based on univariate statistical tests.

    Parameters:
    X (pd.DataFrame): The input features.
    y (pd.Series): The target variable.
    k (int): The number of top features to select.

    Returns:
    pd.DataFrame: The selected features.
    """
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X, y)
    X_selected = selector.transform(X)
    return pd.DataFrame(X_selected, columns=X.columns[selector.get_support()])

def get_feature_scores(X, y):
    """
    Get the scores of features based on univariate statistical tests.

    Parameters:
    X (pd.DataFrame): The input features.
    y (pd.Series): The target variable.

    Returns:
    pd.DataFrame: A DataFrame containing feature names and their corresponding scores.
    """
    selector = SelectKBest(score_func=f_classif, k='all')
    selector.fit(X, y)
    scores = pd.DataFrame({'Feature': X.columns, 'Score': selector.scores_})
    return scores.sort_values(by='Score', ascending=False)