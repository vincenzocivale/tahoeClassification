import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import SequenceClassifierOutput
from typing import List, Optional, Tuple, Union

class MLPConfig(PretrainedConfig):
    """
    Configuration class for the MLPClassifier.
    
    This class stores the configuration of an MLPClassifier, such as input dimension,
    number of labels, hidden layer sizes, and dropout rate. It inherits from
    `PretrainedConfig` to be compatible with the HuggingFace ecosystem.
    """
    model_type = "mlp_classifier"

    def __init__(
        self,
        input_dim: int = 768,
        num_labels: int = 10,
        hidden_dims: List[int] = [256, 128],
        dropout: float = 0.1,
        **kwargs
    ):
        """
        Initializes the MLPConfig.
        
        Args:
            input_dim (int): The dimensionality of the input embedding vectors.
            num_labels (int): The number of output classes for classification.
            hidden_dims (List[int]): A list of integers specifying the size
                                     of each hidden layer.
            dropout (float): The dropout probability for regularization.
        """
        self.input_dim = input_dim
        self.num_labels = num_labels
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        super().__init__(num_labels=num_labels, **kwargs)

class MLPClassifier(PreTrainedModel):
    """
    A Multi-Layer Perceptron (MLP) model for classification, built as a
    HuggingFace `PreTrainedModel`.
    
    This model is designed to take a pre-computed embedding as input and
    perform classification. Its `forward` method is compatible with the
    HuggingFace `Trainer`.
    """
    config_class = MLPConfig

    def __init__(self, config: MLPConfig):
        """
        Initializes the MLPClassifier model.
        
        Args:
            config (MLPConfig): The model configuration object.
        """
        super().__init__(config)
        self.config = config
        
        layers = []
        prev_dim = config.input_dim
        
        # Dynamically create hidden layers based on the config
        for h_dim in config.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(config.dropout))
            prev_dim = h_dim
            
        # The sequential block for the main MLP body
        self.mlp = nn.Sequential(*layers)
        
        # A separate classifier head for the final output layer
        self.classifier_head = nn.Linear(prev_dim, config.num_labels)
        
        # Initialize weights
        self.post_init()

    def forward(
        self,
        embedding: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs # Accepts and ignores other dataset columns
    ) -> Union[Tuple[torch.Tensor], SequenceClassifierOutput]:
        """
        Performs the forward pass of the model.
        
        Args:
            embedding (torch.Tensor): A batch of input embeddings with shape
                                      (batch_size, input_dim).
            labels (torch.Tensor, optional): A batch of true labels with shape
                                             (batch_size,). If provided,
                                             the model computes and returns
                                             the cross-entropy loss.
        
        Returns:
            SequenceClassifierOutput: A dataclass object containing the loss
                                      (if labels are provided) and the logits.
        """
        if embedding is None:
            raise ValueError("Input `embedding` tensor must be provided.")
            
        # Ensure embedding is 2D (batch_size, input_dim)
        if embedding.dim() > 2:
            embedding = embedding.squeeze(1)

        # Pass embeddings through the MLP body
        hidden_state = self.mlp(embedding)
        
        # Get the final classification logits
        logits = self.classifier_head(hidden_state)

        loss = None
        if labels is not None:
            # Calculate loss
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.num_labels), labels.view(-1))

        # Return the standard HuggingFace output object
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=None,
            attentions=None,
        )