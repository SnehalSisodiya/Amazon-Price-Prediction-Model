def cross_validate(model, X, y, cv=5):
    from sklearn.model_selection import KFold
    from sklearn.metrics import mean_squared_error
    import numpy as np

    kf = KFold(n_splits=cv)
    scores = []

    for train_index, test_index in kf.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        score = mean_squared_error(y_test, predictions)
        scores.append(score)

    return np.mean(scores), np.std(scores)

def validate_model(model, X, y, threshold=0.1):
    from sklearn.metrics import mean_absolute_error

    model.fit(X, y)
    predictions = model.predict(X)
    mae = mean_absolute_error(y, predictions)

    if mae < threshold:
        return True, mae
    else:
        return False, mae