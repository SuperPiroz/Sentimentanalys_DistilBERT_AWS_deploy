import torch
import transformers
import sagemaker
from sagemaker.huggingface import HuggingFace
from sagemaker import get_execution_role

# Get the execution role for SageMaker
role = get_execution_role()

# Create SageMaker session
sagemaker_session = sagemaker.Session()

# Define the HuggingFace estimator
huggingface_estimator = HuggingFace(
    entry_point='Script.py',  # Fixed filename to match your actual file
    source_dir='./',
    role=role,
    instance_count=1,
    instance_type='ml.m5.large',  # Changed to CPU instance - more available
    transformers_version='4.26',  # Using supported version from error message
    pytorch_version='1.13',  # Compatible with transformers 4.26
    py_version='py39',  # Updated Python version
    output_path='s3://piroz-multiclass/output/',
    hyperparameters={
        'epochs': 2,
        'train_batch_size': 4,  # Fixed syntax - removed extra quote
        'valid_batch_size': 2,  # Fixed syntax - removed extra quote
        'learning_rate': 1e-05  # Fixed syntax - removed extra quote
    },
    enable_sagemaker_metrics=True
)

# Start training with data from S3
# You need to specify your training data location
training_data_path = 's3://piroz-multiclass/traning_data/'
huggingface_estimator.fit({'training': training_data_path})


