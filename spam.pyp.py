data = {
    'email': [
        'Congratulations! You won a free iPhone',
        'Claim your cash prize now',
        'Meeting scheduled for tomorrow',
        'Please send the project report',
        'Win money instantly',
        'Your account has been updated',
        'Free vacation package available',
        'Let us discuss the assignment'
    ],
    'label': [
        'spam', 'spam', 'ham', 'ham',
        'spam', 'ham', 'spam', 'ham'
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Convert labels to numeric
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Feature extraction
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['email'])
y = df['label_num']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

# User input for prediction
while True:
    email = input("\nEnter email text (or 'exit' to quit): ")

    if email.lower() == 'exit':
        break

    email_vector = vectorizer.transform([email])
    prediction = model.predict(email_vector)[0]

    if prediction == 1:
        print("Result: SPAM Email")
    else:
        print("Result: NOT SPAM (HAM)")