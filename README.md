# News Classification with DistilBERT

This project was developed for learning, deploying, and fine-tuning large language models, specifically the DistilBERT model. The implementation focuses on classifying news articles into four distinct categories: Entertainment, Business, Science, and Health.

## Project Overview

This project demonstrates the process of fine-tuning a pre-trained DistilBERT model for a multi-class classification task using AWS SageMaker. The model was trained on a dataset of news articles (`newsCorpora.csv`) with 50% sampling for faster training iterations.

## Model Performance

The fine-tuned model achieved impressive results:
- **Final Training Accuracy**: 96.09%
- **Final Validation Accuracy**: 95.42%

The confusion matrix and training curves can be found in the `output` directory, showing the model's performance across all four categories.

## Repository Structure

- `data/`: Contains the dataset used for training
- `output/`: Contains training results, including:
  - `confusion_matrix.csv`: Detailed confusion matrix for model evaluation
  - `confusion_matrix.png`: Visual representation of the confusion matrix
  - `training_curves.png`: Learning curves showing model training progress
  - `training_stats.json`: Detailed statistics from the training process
- `Script.py`: Main script for model training
- `Träning.py`: Training utilities and functions
- `inference.py`: Script for model inference
- `*.ipynb`: Jupyter notebooks for exploration, training, and deployment

## AWS Integration

This project is designed to work with AWS SageMaker for model training and deployment, following SageMaker best practices. The implementation includes AWS Lambda function integration for endpoint invocation.

## Getting Started

1. Set up a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt  # Note: requirements.txt needs to be created
```

3. Explore the notebooks in sequential order:
   - EDA.ipynb
   - TrainingNotebook.ipynb
   - Deployment.ipynb

## License

This project is for educational purposes.

## Author

This project was developed by [PyDev](https://pydev.se/). You can read more about my experience with this project in my detailed blog post: [My Experience with DistilBERT and AWS SageMaker](https://pydev.se/rub/).

## Acknowledgments

This project was created as part of an AI course to demonstrate practical applications of transformer models in natural language processing tasks.
