import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizer, DistilBertModel
from tqdm import tqdm
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import json
import warnings
warnings.filterwarnings('ignore')

# Load data from CSV file - SageMaker will copy this from S3 to local path
def load_data():
    # SageMaker sets SM_CHANNEL_TRAINING environment variable
    input_data_dir = os.environ.get('SM_CHANNEL_TRAINING', './data')
    print(f"Looking for data in: {input_data_dir}")
    
    if not os.path.exists(input_data_dir):
        raise ValueError(f"Input directory does not exist: {input_data_dir}")
    
    csv_files = [f for f in os.listdir(input_data_dir) if f.endswith('.csv') or f.endswith('.tsv')]
    
    if not csv_files:
        raise ValueError(f"No CSV/TSV files found in input directory: {input_data_dir}")
    
    csv_path = os.path.join(input_data_dir, csv_files[0])
    print(f"Loading data from: {csv_path}")
    
    # Try different separators with better error handling
    try:
        df = pd.read_csv(csv_path, sep='\t', names=['ID','TITLE','URL','PUBLISHER','CATEGORY','STORY','HOSTNAME','TIMESTAMP'])
        print("Successfully loaded data with tab separator")
    except Exception as e:
        print(f"Tab separator failed: {e}")
        try:
            df = pd.read_csv(csv_path, sep=',', names=['ID','TITLE','URL','PUBLISHER','CATEGORY','STORY','HOSTNAME','TIMESTAMP'])
            print("Successfully loaded data with comma separator")
        except Exception as e2:
            print(f"Comma separator failed: {e2}")
            try:
                df = pd.read_csv(csv_path, names=['ID','TITLE','URL','PUBLISHER','CATEGORY','STORY','HOSTNAME','TIMESTAMP'])
                print("Successfully loaded data with default separator")
            except Exception as e3:
                raise ValueError(f"Failed to load CSV with any separator. Errors: {e}, {e2}, {e3}")
    
    return df

# Load and preprocess data
df = load_data()

# Keep only title and category columns
df = df[['TITLE','CATEGORY']]

# Dictionary to map category abbreviations to full names
my_dict = {
    'e':'Entertainment',
    'b':'Business',
    't':'Science',
    'm':'Health'
}

def update_cat(x):
    return my_dict[x]

# Apply category mapping
df['CATEGORY'] = df['CATEGORY'].apply(lambda x: update_cat(x))

# HALVERA DATASETTET - ta bara 50% av datan
df = df.sample(frac=0.5, random_state=42)
df = df.reset_index(drop=True)

print(f"Dataset size after sampling: {len(df)}")

# Encode categories to numerical values
encode_dict = {}
def encode_cat(x):
    if x not in encode_dict.keys():
        encode_dict[x] = len(encode_dict)
    return encode_dict[x]

df['ENCODE_CAT'] = df['CATEGORY'].apply(lambda x: encode_cat(x))
df = df.reset_index(drop=True)

# Initialize tokenizer
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

# Custom Dataset class for news data
class NewsDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len):
        self.len = len(dataframe)
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __getitem__(self, index):
        title = str(self.data.iloc[index, 0])
        title = " ".join(title.split())
        inputs = self.tokenizer.encode_plus(
            title,
            None,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            return_token_type_ids=True,
            truncation=True
        )
        ids = inputs['input_ids']
        mask = inputs['attention_mask']

        return {
            'ids': torch.tensor(ids, dtype=torch.long),
            'mask': torch.tensor(mask, dtype=torch.long),
            'targets': torch.tensor(self.data.iloc[index, 2], dtype=torch.long)
        }

    def __len__(self):
        return self.len

# Split data into train and test sets (80-20 split)
train_size = 0.8
train_dataset = df.sample(frac=train_size, random_state=200)
test_dataset = df.drop(train_dataset.index).reset_index(drop=True)
train_dataset = train_dataset.reset_index(drop=True)

print("Full dataset: {}".format(df.shape))
print("Train dataset: {}".format(train_dataset.shape))
print("Test dataset: {}".format(test_dataset.shape))

# Training parameters - will be overridden by hyperparameters from SageMaker
MAX_LEN = 512
TRAIN_BATCH_SIZE = 4
VALID_BATCH_SIZE = 2

# Create dataset objects
training_set = NewsDataset(train_dataset, tokenizer, MAX_LEN)
testing_set = NewsDataset(test_dataset, tokenizer, MAX_LEN)

# DataLoader parameters
train_parameters = {
    'batch_size': TRAIN_BATCH_SIZE,
    'shuffle': True,
    'num_workers': 0
}
test_parameters = {
    'batch_size': VALID_BATCH_SIZE,
    'shuffle': False,  # Important for confusion matrix
    'num_workers': 0
}

# Create DataLoaders
training_loader = DataLoader(training_set, **train_parameters)
testing_loader = DataLoader(testing_set, **test_parameters)

# DistilBERT model class for classification
class DistilBERTClass(torch.nn.Module):
    def __init__(self):
        super(DistilBERTClass, self).__init__()
        self.l1 = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.pre_classifier = torch.nn.Linear(768, 768)
        self.dropout = torch.nn.Dropout(0.3)
        self.classifier = torch.nn.Linear(768, 4)  # 4 output classes

    def forward(self, input_ids, attention_mask):
        output_1 = self.l1(input_ids=input_ids, attention_mask=attention_mask)
        hidden_state = output_1[0]
        pooler = hidden_state[:, 0]  # Use [CLS] token representation
        pooler = self.pre_classifier(pooler)
        pooler = torch.nn.ReLU()(pooler)
        pooler = self.dropout(pooler)
        output = self.classifier(pooler)
        return output

# Function to calculate accuracy
def calculate_accu(big_idx, targets):
    n_correct = (big_idx == targets).sum().item()
    return n_correct

# Lists to store training/validation metrics for plotting
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

# Training function
def train(epoch, model, device, training_loader, optimizer, loss_function):
    tr_loss = 0
    n_correct = 0
    nb_tr_steps = 0
    nb_tr_examples = 0
    model.train()

    for _, data in enumerate(training_loader, 0):
        ids = data['ids'].to(device, dtype=torch.long)
        mask = data['mask'].to(device, dtype=torch.long)
        targets = data['targets'].to(device, dtype=torch.long)

        outputs = model(ids, mask)
        loss = loss_function(outputs, targets)
        tr_loss += loss.item()
        big_val, big_idx = torch.max(outputs.data, dim=1)
        n_correct += calculate_accu(big_idx, targets)

        nb_tr_steps += 1
        nb_tr_examples += targets.size(0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    epoch_loss = tr_loss / nb_tr_steps
    epoch_accu = (n_correct * 100) / nb_tr_examples
    
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_accu)
    
    print(f"Training Loss Epoch {epoch}: {epoch_loss:.4f}")
    print(f"Training Accuracy Epoch {epoch}: {epoch_accu:.2f}%")

    return epoch_loss, epoch_accu

# Validation function with confusion matrix data collection
def valid(epoch, model, testing_loader, device, loss_function):
    model.eval()
    n_correct = 0
    tr_loss = 0
    nb_tr_steps = 0
    nb_tr_examples = 0
    
    # For confusion matrix
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for _, data in enumerate(testing_loader, 0):
            ids = data['ids'].to(device, dtype=torch.long)
            mask = data['mask'].to(device, dtype=torch.long)
            targets = data['targets'].to(device, dtype=torch.long)

            outputs = model(ids, mask)
            loss = loss_function(outputs, targets)
            tr_loss += loss.item()
            big_val, big_idx = torch.max(outputs.data, dim=1)
            n_correct += calculate_accu(big_idx, targets)

            # Store predictions and targets for confusion matrix
            all_predictions.extend(big_idx.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

            nb_tr_steps += 1
            nb_tr_examples += targets.size(0)

    epoch_loss = tr_loss / nb_tr_steps
    epoch_accu = (n_correct * 100) / nb_tr_examples
    
    val_losses.append(epoch_loss)
    val_accuracies.append(epoch_accu)
    
    print(f"Validation Loss Epoch {epoch}: {epoch_loss:.4f}")
    print(f"Validation Accuracy Epoch {epoch}: {epoch_accu:.2f}%")

    return epoch_loss, epoch_accu, all_predictions, all_targets

# Function to plot training curves
def plot_training_curves(output_dir):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss', marker='o')
    plt.plot(val_losses, label='Validation Loss', marker='o')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Training Accuracy', marker='o')
    plt.plot(val_accuracies, label='Validation Accuracy', marker='o')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    
    # Spara till output directory
    plot_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Training curves saved to: {plot_path}")

# Function to plot confusion matrix
def plot_confusion_matrix(all_predictions, all_targets, class_names, output_dir):
    cm = confusion_matrix(all_targets, all_predictions)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    # Spara till output directory
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    print(f"Confusion matrix saved to: {cm_path}")
    
    # Spara även numeriska data som CSV för senare analys
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_csv_path = os.path.join(output_dir, 'confusion_matrix.csv')
    cm_df.to_csv(cm_csv_path)
    print(f"Confusion matrix data saved to: {cm_csv_path}")
    
    # Calculate and print class-wise accuracy
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    print("\nClass-wise Accuracy:")
    for i, class_name in enumerate(class_names):
        print(f"{class_name}: {class_accuracy[i]:.3f}")

# Main function to run training
def main():
    print("Starting training with half the dataset...")
    
    # Parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--valid_batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_len", type=int, default=512)
    args = parser.parse_args()
    
    # Update global parameters with hyperparameters from SageMaker
    global MAX_LEN, TRAIN_BATCH_SIZE, VALID_BATCH_SIZE
    MAX_LEN = args.max_len
    TRAIN_BATCH_SIZE = args.train_batch_size
    VALID_BATCH_SIZE = args.valid_batch_size
    
    # Recreate DataLoaders with updated batch sizes
    global training_loader, testing_loader
    train_parameters['batch_size'] = TRAIN_BATCH_SIZE
    test_parameters['batch_size'] = VALID_BATCH_SIZE
    training_loader = DataLoader(training_set, **train_parameters)
    testing_loader = DataLoader(testing_set, **test_parameters)

    # SageMaker sets these environment variables automatically
    model_dir = os.environ.get('SM_MODEL_DIR', '/opt/ml/model')
    output_data_dir = os.environ.get('SM_OUTPUT_DATA_DIR', '/opt/ml/output/data')
    
    # Create directories if they don't exist
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_data_dir, exist_ok=True)
    
    print(f"Model will be saved to: {model_dir}")
    print(f"Output data will be saved to: {output_data_dir}")

    # Set device (GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model components
    model = DistilBERTClass()
    model.to(device)

    # Set optimizer and loss function
    optimizer = torch.optim.Adam(params=model.parameters(), lr=args.learning_rate)
    loss_function = torch.nn.CrossEntropyLoss()

    # Training loop
    EPOCHS = args.epochs
    all_val_predictions = []
    all_val_targets = []
    
    for epoch in range(EPOCHS):
        print(f"\n=== Starting epoch: {epoch + 1}/{EPOCHS} ===")
        
        # Train
        train_loss, train_acc = train(epoch + 1, model, device, training_loader, optimizer, loss_function)
        
        # Validate and collect predictions for confusion matrix
        val_loss, val_acc, predictions, targets = valid(epoch + 1, model, testing_loader, device, loss_function)
        all_val_predictions.extend(predictions)
        all_val_targets.extend(targets)

    # Plot training curves
    plot_training_curves(output_data_dir)
    
    # Plot confusion matrix
    class_names = list(encode_dict.keys())
    plot_confusion_matrix(all_val_predictions, all_val_targets, class_names, output_data_dir)

    # Save training statistics as JSON
    training_stats = {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'val_losses': val_losses,
        'val_accuracies': val_accuracies,
        'final_train_accuracy': train_accuracies[-1],
        'final_val_accuracy': val_accuracies[-1],
        'class_encoding': encode_dict
    }
    
    stats_path = os.path.join(output_data_dir, 'training_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(training_stats, f, indent=2)
    
    print(f"Training statistics saved to: {stats_path}")

    # Save model and tokenizer
    output_model_file = os.path.join(model_dir, 'pytorch_distilbert_news.bin')
    torch.save(model.state_dict(), output_model_file)
    
    # Save tokenizer vocabulary
    tokenizer.save_vocabulary(model_dir)
    
    # Save encoding dictionary
    with open(os.path.join(model_dir, 'category_encoding.json'), 'w') as f:
        json.dump(encode_dict, f, indent=2)
    
    print(f"Model saved to: {output_model_file}")
    print("Training completed successfully!")
    
    # Print final results
    print(f"\n=== FINAL RESULTS ===")
    print(f"Final Training Accuracy: {train_accuracies[-1]:.2f}%")
    print(f"Final Validation Accuracy: {val_accuracies[-1]:.2f}%")

if __name__ == '__main__':
    main()