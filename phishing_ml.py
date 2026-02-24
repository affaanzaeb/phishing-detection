import pandas as pd
import numpy as np
import re
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

class PhishingURLDetector:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.features = []
    
    def extract_features(self, url):
        """Extract features from a URL for phishing detection"""
        features = {}
        
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            path = parsed.path
            query = parsed.query
            
            # URL length features
            features['url_length'] = len(url)
            features['domain_length'] = len(domain)
            features['path_length'] = len(path)
            
            # Character count features
            features['num_dots'] = url.count('.')
            features['num_hyphens'] = url.count('-')
            features['num_underscores'] = url.count('_')
            features['num_slashes'] = url.count('/')
            features['num_digits'] = sum(c.isdigit() for c in url)
            features['num_params'] = len(query.split('&')) if query else 0
            
            # Suspicious patterns
            features['has_ip'] = bool(re.search(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', domain))
            features['has_suspicious_words'] = bool(re.search(
                r'(secure|account|update|confirm|verify|login|bank|paypal|amazon)', 
                url.lower()
            ))
            features['has_url_shortener'] = bool(re.search(
                r'(bit\.ly|tinyurl|t\.co|short|tiny)', 
                domain
            ))
            
            # Domain structure
            features['subdomain_count'] = len(domain.split('.')) - 2 if '.' in domain else 0
            features['has_www'] = domain.startswith('www.')
            features['is_https'] = parsed.scheme == 'https'
            
            # Suspicious characters
            features['has_at_symbol'] = '@' in url
            features['has_double_slash_redirect'] = '//' in path
            features['has_suspicious_tld'] = domain.split('.')[-1] in ['tk', 'ml', 'ga', 'cf']
            
            # Length ratios
            features['domain_url_ratio'] = len(domain) / len(url) if len(url) > 0 else 0
            features['path_url_ratio'] = len(path) / len(url) if len(url) > 0 else 0
            
            # Entropy (randomness) of domain
            if domain:
                entropy = -sum(p * np.log2(p) for p in 
                              [domain.count(c) / len(domain) for c in set(domain)] 
                              if p > 0)
                features['domain_entropy'] = entropy
            else:
                features['domain_entropy'] = 0
                
        except Exception as e:
            print(f"Error processing URL {url}: {e}")
            # Return default features if URL parsing fails
            features = {key: 0 for key in [
                'url_length', 'domain_length', 'path_length', 'num_dots',
                'num_hyphens', 'num_underscores', 'num_slashes', 'num_digits',
                'num_params', 'has_ip', 'has_suspicious_words', 'has_url_shortener',
                'subdomain_count', 'has_www', 'is_https', 'has_at_symbol',
                'has_double_slash_redirect', 'has_suspicious_tld',
                'domain_url_ratio', 'path_url_ratio', 'domain_entropy'
            ]}
        
        return features
    
    def prepare_data(self, df, url_column='url', label_column='label'):
        """Prepare data by extracting features from URLs"""
        print("Extracting features from URLs...")
        
        # Extract features for all URLs
        features_list = []
        for idx, url in enumerate(df[url_column]):
            if idx % 1000 == 0:
                print(f"Processed {idx}/{len(df)} URLs")
            features_list.append(self.extract_features(url))
        
        # Convert to DataFrame
        features_df = pd.DataFrame(features_list)
        
        # Store feature names
        self.features = features_df.columns.tolist()
        
        # Combine with labels
        X = features_df.values
        y = df[label_column].values
        
        return X, y
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """Train the phishing detection model"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest model
        print("Training Random Forest model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=random_state,
            n_jobs=-1
        )
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)
        test_pred_proba = self.model.predict_proba(X_test_scaled)
        
        print(f"Training Accuracy: {accuracy_score(y_train, train_pred):.4f}")
        print(f"Testing Accuracy: {accuracy_score(y_test, test_pred):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, test_pred))
        
        return X_train_scaled, X_test_scaled, y_train, y_test, train_pred, test_pred, test_pred_proba
    
    def predict(self, url):
        """Predict if a single URL is phishing or legitimate"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        features = self.extract_features(url)
        X = np.array([list(features.values())]).reshape(1, -1)
        X_scaled = self.scaler.transform(X)
        
        prediction = self.model.predict(X_scaled)[0]
        probability = self.model.predict_proba(X_scaled)[0]
        
        return {
            'url': url,
            'prediction': 'Phishing' if prediction == 1 else 'Legitimate',
            'confidence': max(probability) * 100,
            'phishing_probability': probability[1] * 100,
            'legitimate_probability': probability[0] * 100,
            'features': features
        }
    
    def predict_multiple_urls(self, urls):
        """Predict multiple URLs at once"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        results = []
        for url in urls:
            try:
                result = self.predict(url)
                results.append(result)
            except Exception as e:
                print(f"Error predicting URL {url}: {e}")
                results.append({
                    'url': url,
                    'prediction': 'Error',
                    'confidence': 0,
                    'phishing_probability': 0,
                    'legitimate_probability': 0,
                    'error': str(e)
                })
        return results
    
    def plot_feature_importance(self, top_n=15):
        """Plot feature importance"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        importance = self.model.feature_importances_
        indices = np.argsort(importance)[::-1][:top_n]
        
        plt.figure(figsize=(12, 8))
        plt.title(f'Top {top_n} Feature Importance')
        plt.bar(range(top_n), importance[indices], color='skyblue', edgecolor='navy')
        plt.xticks(range(top_n), [self.features[i] for i in indices], rotation=45, ha='right')
        plt.ylabel('Importance Score')
        plt.xlabel('Features')
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Legitimate', 'Phishing'],
                   yticklabels=['Legitimate', 'Phishing'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curve(self, y_true, y_pred_proba):
        """Plot ROC curve and calculate AUC"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        
        # Create the plot
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                 label=f'ROC Curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                 label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Phishing URL Detection')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return roc_auc
    
    def display_sample_predictions(self, test_urls):
        """Display predictions for sample URLs"""
        print("\n" + "="*80)
        print(" SAMPLE URL PREDICTIONS")
        print("="*80)
        
        results = self.predict_multiple_urls(test_urls)
        
        for i, result in enumerate(results, 1):
            print(f"\n--- Sample {i} ---")
            print(f"URL: {result['url']}")
            
            if 'error' in result:
                print(f"   ERROR: {result['error']}")
                continue
            
            status_emoji = "PHISHING" if result['prediction'] == 'Phishing' else "LEGITIMATE"
            print(f"Status: {status_emoji}")
            print(f"Confidence: {result['confidence']:.1f}%")
            print(f"Phishing Probability: {result['phishing_probability']:.1f}%")
            print(f"Legitimate Probability: {result['legitimate_probability']:.1f}%")
            
            # Risk assessment
            if result['phishing_probability'] > 80:
                risk_level = "HIGH RISK"
            elif result['phishing_probability'] > 50:
                risk_level = "MEDIUM RISK"
            elif result['phishing_probability'] > 20:
                risk_level = "LOW RISK"
            else:
                risk_level = "VERY LOW RISK"
            
            print(f"Risk Level: {risk_level}")
            
            # Key suspicious features
            features = result['features']
            suspicious_features = []
            
            if features.get('has_ip', 0):
                suspicious_features.append("Contains IP address")
            if features.get('has_suspicious_words', 0):
                suspicious_features.append("Contains suspicious keywords")
            if features.get('has_url_shortener', 0):
                suspicious_features.append("Uses URL shortener")
            if features.get('has_suspicious_tld', 0):
                suspicious_features.append("Suspicious domain extension")
            if features.get('url_length', 0) > 100:
                suspicious_features.append("Very long URL")
            if features.get('subdomain_count', 0) > 3:
                suspicious_features.append("Many subdomains")
            
            if suspicious_features:
                print("Suspicious indicators:")
                for feature in suspicious_features:
                    print(f"   - {feature}")
        
        print("\n" + "="*80)


def main():
    # Load your CSV dataset
    print("Starting Phishing URL Detector...")
    print("Loading dataset...")
    
    try:
        df = pd.read_csv("C:/Users/Mohammad Affaan/OneDrive/Documents/Applicative project/labeled_urls_2.csv")
        print(f"Dataset loaded with {len(df)} URLs")
        print(f"Columns: {df.columns.tolist()}")
        
        # Handle different column name cases
        url_col = None
        label_col = None
        
        # Find URL column (case insensitive)
        for col in df.columns:
            if col.lower() in ['url', 'urls', 'website', 'link']:
                url_col = col
                break
        
        # Find label column (case insensitive)
        for col in df.columns:
            if col.lower() in ['label', 'labels', 'class', 'target', 'result']:
                label_col = col
                break
        
        if url_col is None or label_col is None:
            print(f"Could not find URL or Label columns. Available columns: {df.columns.tolist()}")
            print("Please make sure your CSV has URL and Label columns")
            return
        
        print(f"Using URL column: '{url_col}' and Label column: '{label_col}'")
        print(f"Label distribution:\n{df[label_col].value_counts()}")
        
        # Initialize detector
        detector = PhishingURLDetector()
        
        # Prepare data
        X, y = detector.prepare_data(df, url_column=url_col, label_column=label_col)
        
        # Train model
        print("\nTraining the model...")
        X_train, X_test, y_train, y_test, train_pred, test_pred, test_pred_proba = detector.train(X, y)
        
        print("\nModel training completed!")
        
        # Display all visualizations automatically
        print("\nGenerating visualizations...")
        
        # 1. Feature Importance Plot
        print("Displaying Feature Importance...")
        detector.plot_feature_importance()
        
        # 2. Confusion Matrix
        print("Displaying Confusion Matrix...")
        detector.plot_confusion_matrix(y_test, test_pred)
        
        # 3. ROC Curve
        print("Displaying ROC Curve...")
        auc_score = detector.plot_roc_curve(y_test, test_pred_proba)
        print(f"\nAUC Score: {auc_score:.4f}")
        if auc_score > 0.9:
            print("Excellent model performance!")
        elif auc_score > 0.8:
            print("Good model performance!")
        elif auc_score > 0.7:
            print("Fair model performance!")
        else:
            print("Model needs improvement.")
        
        # 4. Sample URL Predictions
        test_urls = [
            'https://www.google.com',
            'http://secure-paypal-update.suspicious-domain.tk/login',
            'https://github.com/user/repo',
            'http://bit.ly/suspicious123',
            'https://www.facebook.com',
            'http://bank-security-update.fake-site.ml/verify-account',
            'https://www.amazon.com',
            'http://phishing-site.malicious.com/steal-data'
        ]
        
        detector.display_sample_predictions(test_urls)
        
        print("\nAll analysis completed! Check the popup windows for visualizations.")
        
        # Add interactive input mode after showing all visualizations
        print("\n" + "="*60)
        print(" INTERACTIVE URL TESTING MODE")
        print("="*60)
        print("Now you can test your own URLs!")
        print("Type 'quit' to exit")
        print("-"*60)
        
        while True:
            try:
                user_input = input("\nEnter URL to test: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q', '']:
                    print("Thanks for using the Phishing URL Detector!")
                    break
                
                # Add protocol if missing
                if not user_input.startswith(('http://', 'https://')):
                    user_input = 'https://' + user_input
                
                # Make prediction
                result = detector.predict(user_input)
                
                # Display result
                print("\n" + "="*50)
                print(" PREDICTION RESULT")
                print("="*50)
                print(f"URL: {result['url']}")
                
                status = "PHISHING" if result['prediction'] == 'Phishing' else "LEGITIMATE"
                print(f"Status: {status}")
                print(f"Confidence: {result['confidence']:.1f}%")
                print(f"Phishing Probability: {result['phishing_probability']:.1f}%")
                print(f"Legitimate Probability: {result['legitimate_probability']:.1f}%")
                
                # Risk assessment
                if result['phishing_probability'] > 80:
                    risk_level = "HIGH RISK"
                elif result['phishing_probability'] > 50:
                    risk_level = "MEDIUM RISK"
                elif result['phishing_probability'] > 20:
                    risk_level = "LOW RISK"
                else:
                    risk_level = "VERY LOW RISK"
                
                print(f"Risk Level: {risk_level}")
                
                # Show suspicious features
                features = result['features']
                suspicious_features = []
                
                if features.get('has_ip', 0):
                    suspicious_features.append("Contains IP address")
                if features.get('has_suspicious_words', 0):
                    suspicious_features.append("Contains suspicious keywords")
                if features.get('has_url_shortener', 0):
                    suspicious_features.append("Uses URL shortener")
                if features.get('has_suspicious_tld', 0):
                    suspicious_features.append("Suspicious domain extension")
                if features.get('url_length', 0) > 100:
                    suspicious_features.append("Very long URL")
                if features.get('subdomain_count', 0) > 3:
                    suspicious_features.append("Many subdomains")
                
                if suspicious_features:
                    print("Suspicious indicators:")
                    for feature in suspicious_features:
                        print(f"   - {feature}")
                
                print("="*50)
                
            except KeyboardInterrupt:
                print("\n\nExiting... Thanks for using the detector!")
                break
            except Exception as e:
                print(f"Error analyzing URL: {e}")
        
    except FileNotFoundError:
        print("CSV file not found. Using sample data for demonstration...")
        
        # sample data for demonstration
        sample_data = {
            'url': [
                'https://www.google.com',
                'https://www.facebook.com',
                'http://secure-bank-update.suspicious.tk/login',
                'https://github.com',
                'http://paypal-security-update.fake-site.ml',
                'https://www.amazon.com',
                'http://bit.ly/sus123',
                'https://stackoverflow.com',
                'http://banking-security.fake-domain.com/update-info',
                'https://www.microsoft.com',
                'http://fake-google.malicious.tk/login',
                'https://www.wikipedia.org',
                'http://suspicious-amazon.com.fake.ml/account',
                'https://www.linkedin.com',
                'http://phishing-facebook.tk/steal-password'
            ],
            'label': [0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        }
        
        df = pd.DataFrame(sample_data)
        print("Using sample data for demonstration...")
        
        detector = PhishingURLDetector()
        X, y = detector.prepare_data(df)
        X_train, X_test, y_train, y_test, train_pred, test_pred, test_pred_proba = detector.train(X, y)
        
        print("\nGenerating visualizations with sample data...")
        
        # Display all visualizations
        detector.plot_feature_importance()
        detector.plot_confusion_matrix(y_test, test_pred)
        auc_score = detector.plot_roc_curve(y_test, test_pred_proba)
        print(f"AUC Score: {auc_score:.4f}")
        
        # Sample predictions
        test_urls = [
            'https://www.google.com',
            'http://suspicious-bank.tk/login',
            'https://www.github.com',
            'http://fake-paypal.malicious.com'
        ]
        detector.display_sample_predictions(test_urls)


if __name__ == "__main__":
    main()

    # ===============================
# QR Code Feature (Add-on)
# ===============================
import cv2
from pyzbar.pyzbar import decode
from PIL import Image

def extract_qr_url(image_path):
    """Extract URL from QR code image"""
    img = cv2.imread(image_path)
    decoded_objs = decode(img)
    urls = [obj.data.decode('utf-8') for obj in decoded_objs]
    return urls

def check_qr_code(image_path, model, scaler):
    """Check if QR code URL is phishing or legitimate"""
    urls = extract_qr_url(image_path)
    results = []
    for url in urls:
        features = extract_features(url)  # uses your existing function
        features_scaled = scaler.transform([features])
        prediction = model.predict(features_scaled)[0]
        results.append((url, "Phishing" if prediction == 1 else "Legitimate"))
    return results

# Example usage after training:
# qr_results = check_qr_code("sample_qr.png", model, scaler)
# for url, verdict in qr_results:
#     print(f"[QR] {url} --> {verdict}")
