import string
import pandas as pd
from textblob import TextBlob

# Step 1: Function to load the CSV dataset
def load_dataset(file_path):
    # Read the data using pandas with utf-8 encoding and return it
    df = pd.read_csv(file_path, encoding='utf-8')
    return df

# Step 2: Function to clean raw text strings
def clean_review_text(text):
    # Convert all characters to lowercase
    text = str(text).lower()
    
    # Remove punctuation marks like dots, commas, and exclamation marks
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Define a simple list of stop words to filter out
    stop_words = ["is", "the", "and", "a", "an", "in", "on", "at", "to", "for", "of", "with", "it"]
    
    # Split text into single words
    words = text.split()
    
    # Filter out the stop words from our word list
    cleaned_words = [w for w in words if w not in stop_words]
    
    # Join the words back into one clean sentence
    return " ".join(cleaned_words)

# Step 3: Function to analyze sentiment using TextBlob library
def analyze_sentiment(text):
    # Create a TextBlob object
    blob = TextBlob(text)
    
    # Get the polarity score between -1.0 (Negative) and 1.0 (Positive)
    score = blob.sentiment.polarity
    
    # Categorize the score into positive, negative, or neutral
    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"

# Main program block
if __name__ == "__main__":
    print("--- NLP Sentiment Analysis Project Started ---")
    
    # Target file name that you downloaded
    file_name = "restaurant_reviews.csv"
    
    # Load data
    df = load_dataset(file_name)
    print("Dataset successfully loaded.")
    
    # Target column name in our CSV file is 'Review'
    review_column = "Review"
    
    # Clean text data in the 'Review' column
    print("Cleaning text rows, please wait...")
    df["Cleaned_Review"] = df[review_column].apply(clean_review_text)
    
    # Apply sentiment analysis
    print("Running sentiment analysis model...")
    df["Sentiment_Result"] = df["Cleaned_Review"].apply(analyze_sentiment)
    
    # Step 4: Display final statistics for the company requirements
    print("\n--- Final Statistics ---")
    stats = df["Sentiment_Result"].value_counts()
    print(stats)
    
    # Save results to a new output file as requested
    output_name = "analyzed_reviews.csv"
    df.to_csv(output_name, index=False)
    print(f"\nSaved successfully to: {output_name}")