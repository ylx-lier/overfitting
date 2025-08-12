def accuracy(y_true, y_pred):
    """Calculate accuracy of predictions."""
    correct = (y_true == y_pred).sum().item()
    total = y_true.size(0)
    return correct / total if total > 0 else 0.0

def precision(y_true, y_pred):
    """Calculate precision of predictions."""
    true_positive = ((y_true == 1) & (y_pred == 1)).sum().item()
    false_positive = ((y_true == 0) & (y_pred == 1)).sum().item()
    return true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0.0

def recall(y_true, y_pred):
    """Calculate recall of predictions."""
    true_positive = ((y_true == 1) & (y_pred == 1)).sum().item()
    false_negative = ((y_true == 1) & (y_pred == 0)).sum().item()
    return true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0.0

def f1_score(y_true, y_pred):
    """Calculate F1 score of predictions."""
    prec = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)
    return 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

def classification_report(y_true, y_pred):
    """Generate a classification report."""
    acc = accuracy(y_true, y_pred)
    prec = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    report = {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1
    }
    
    return report