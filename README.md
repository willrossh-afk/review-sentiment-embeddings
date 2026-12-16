# Review Sentiment with Word Embeddings

This experiment asks how the choice of word representation affects binary sentiment classification of product reviews. It compares representations using the same downstream GRU classifier and grouped evaluation splits.

## Data and evaluation

The notebook uses labeled review text from Amazon Polarity. It groups duplicates by normalized text before using stratified group folds for training, validation, and testing. Review excerpts are withheld from the retained outputs.

## Method

The comparison covers CBOW embeddings, embeddings obtained through an OpenAI service, and embeddings learned from scratch. Validation supports model selection. The final comparison uses the shared test set. The notebook preserves the original aggregate test table as plain text.

## Historical results

| Representation | Historical test macro F1 |
| --- | ---: |
| CBOW | 0.8430 |
| OpenAI | 0.8752 |
| Learned from scratch | 0.8818 |

## Interpretation

The learned-from-scratch condition scored highest in this setup. The small difference from the OpenAI representation is specific to these splits and training choices. Model service access and any original cached embeddings would require separate authorization.

![Historical test ROC and precision–recall curves](assets/test-roc-and-pr.png)

## Repository contents

- [Grouped sentiment evaluation across three embedding approaches](notebooks/sentiment-embeddings.ipynb)

## Technical environment and access

Python dependencies were identified from the archived code and documented in [requirements.txt](requirements.txt). Historical package versions and runtime compatibility were not verified. Some original cells reference a managed Colab environment or external services.

Input datasets are excluded. The experiments were not rerun during preparation. Reproduction would require access to the original inputs and environment.

Academic project. The corpus is [Amazon Polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity). The archived comparison references OpenAI text-embedding-3-small via its API. Included historical outputs summarize classifier performance and training diagnostics. Individual vectors, word-level projections and review examples are omitted.

## Diagnostic figure

Shows the training and validation behavior that precedes the test comparison.

![Historical loss and validation F1 across embedding approaches](assets/validation-learning-curves.png)
