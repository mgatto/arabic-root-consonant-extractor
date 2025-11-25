import math
import sys
import time

import pandas as pd
import torch
import torch.nn as nn

from MushafDataProvider import MushafDataProvider
from MushafDataset import MushafDataset
from RootsModel import RootsModel

# from sklearn.metrics import classification_report

print(f"PyTorch version: {torch.__version__}\n")

"""Goal: predict the triliteral root from a given word """

batch_size = 16


# Check if CUDA or MPS are available
device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
    device = torch.device("mps")

torch.set_default_device(device)
print(f"Using device = {torch.get_default_device()}")


# Load and filter the al-Mus'haf dataset to only the relevant columns.

# If the parquet file already exists, skip filtering.
try:
    roots_df: pd.DataFrame = pd.read_parquet("mushaf_roots_dataset.parquet")
    print("Parquet file found. Loaded dataset from disk.\n")
except FileNotFoundError as fne:
    # Create the dataset and save it to disk
    print("Parquet file not found. Creating dataset...\n", fne)
    provider = MushafDataProvider("Al-Mus'haf_Corpus_Arabic_standard_tagset.csv")
    roots_df = provider.prepare_roots(classification="strong", radicals=3)
    roots_df.to_parquet("mushaf_roots_dataset.parquet")
except Exception as e:
    print("Cannot continue. Error loading or creating the dataset:", e)
    sys.exit(1)

# Create the dataset object for PyTorch.
roots_dataset = MushafDataset(roots_df, locale="ar_AE.UTF-8")

# split into training and test sets now.
train_set, test_set = torch.utils.data.random_split(
    roots_dataset,
    [0.85, 0.15],
    generator=torch.Generator(device=device).manual_seed(2024),
)
roots_loader = torch.utils.data.DataLoader(
    train_set,
    batch_size=batch_size,
    shuffle=True,
    generator=torch.Generator(device=device),
)
print(f"train examples = {len(train_set)}, validation examples = {len(test_set)}")


model = RootsModel(
    len(roots_dataset.vectorizer.vocabulary_), 128, len(roots_dataset.labels)
)
print(model)

# batch_first=True: Ensures the input tensor is in the format (batch_size, sequence_length, features).
# final layer is Linear for the actual classification: in_features: Should match hidden_size of the recurrent layer; out_features: The total number of unique labels.
# use nn.Softmax(dim=1) "for multi-class classification (where only one label is true)"

criterion = nn.CrossEntropyLoss()

# optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)  # default lr for Adam is 0.001

report_every = 10
model.train()  # set the model to training mode

start = time.time()
print(f"training on data set with n = {len(train_set)}")

# just one epoch for testing for now
for epoch in range(1):
    for batch_idx, (batch_samples, batch_labels) in enumerate(roots_loader):
        # print(f"Epoch {epoch}, Batch {batch_idx}, X_batch shape: {batch_samples.shape}, y_batch shape: {batch_labels.shape}")
        optimizer.zero_grad()

        hotted_samples = (
            nn.functional.one_hot(
                batch_samples, num_classes=len(roots_dataset.vectorizer.vocabulary_)
            )
            .type(torch.FloatTensor)
            .unsqueeze(0)
        ).to(device)
        #  Without unsqueeze() softmax complains about dimensions.

        # re-casting prevents i64 square error on MPS device
        outputs = model(hotted_samples[0]).to(
            torch.float32
        )  # TODO 4D --> 3D is absurd BUT, it is now the correct shape for crossentropyloss

        #  no, we can't get a list of indcies, it wants the logits where shape = (batch_size, num_classes)
        #  "The target data type is required to be long when using class indices."
        fixed_labels = batch_labels.flatten().to(
            torch.long
        )  # this massaging is also absurd

        loss = criterion(
            outputs,
            fixed_labels,
        )
        print(f"Loss: {loss.item():.4f}")

        loss.backward()
        # nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()

        if batch_idx % report_every == 0:
            print(
                f"{batch_idx} ({batch_idx / (epoch + 1):.0%}): \t average batch loss = {loss}"
            )


end = time.time()
print(f"Training completed in {end - start:.2f} seconds.")

# report = classification_report(true_labels, predicted_labels)
# print(report)
# report = classification_report(true_labels, predicted_labels)
# print(report)

sys.exit(0)
# --------------------------------#

"""
"One heuristic is to use the fourth root of the number of categories (number_of_categories**0.25), though this is not a strict rule."
"""
# desired dimension of the character embeddings. TODO but is it optimal?
embedding_dim = math.ceil((len(roots_dataset.labels) ** 0.25))
num_embeddings = len(
    roots_dataset.vectorizer.vocabulary_
)  # Size of the character vocabulary

print(
    f"Number of unique characters (num_embeddings): {num_embeddings}, Embedding dimension: {embedding_dim}"
)

# TODO actually use the embedding layer in the model...
# Wait, I think embedding_dim is the **desired** size of the resulting embedding.
char_embedding_layer = nn.Embedding(
    num_embeddings,
    embedding_dim,
    padding_idx=roots_dataset.vectorizer.index_of(
        "<pad>"
    ),  # get the numeric index of the <pad> token
    # L2 norm (from Gus)
    norm_type=2,  # ME: why this?
    # max val for a dim. will be 1 (from Gus)
    max_norm=1,  # ME: why this?
)

# https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html says we need to convert Unicode to plain ASCII to limit the RNN input layers.
# - [ ] How does Torch RNNs handle Unicode input? Do we need to pre-process it to ASCII?
