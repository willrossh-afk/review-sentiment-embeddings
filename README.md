# Review Sentiment with Word Embeddings

This experiment asks how the choice of word representation affects binary sentiment classification of product reviews. The comparison uses a shared GRU evaluation design and keeps duplicate reviews together across the train, validation, and test splits.

## Data and Evaluation

The notebook uses labeled review text from Amazon Polarity. It groups duplicates by normalized text before using stratified group folds for training, validation, and testing. Review excerpts are withheld from the retained outputs.

## Method

The comparison covers CBOW embeddings, embeddings obtained through an OpenAI service, and embeddings learned from scratch. Validation supports model selection. The final comparison uses the shared test set. The notebook preserves the original aggregate test table as plain text.

## Historical Results

| Representation | Historical test macro F1 |
| --- | ---: |
| CBOW | 0.8430 |
| OpenAI | 0.8752 |
| Learned from scratch | 0.8818 |

## Interpretation

The learned-from-scratch condition scored highest in this setup. The difference is specific to the historical splits, architecture, and training choices. It does not establish how the representations would rank on another corpus or task. Recreating the API-based condition would require current service access.

## Selected Visualizations

![Historical test ROC and precision–recall curves](assets/test-roc-and-pr.png)

The learning curves show how validation performance evolved before the final test comparison.

![Historical loss and validation F1 across embedding approaches](assets/validation-learning-curves.png)

## Repository Structure

- [Grouped sentiment evaluation across three embedding approaches](notebooks/sentiment-embeddings.ipynb)

## Reproducibility and Data Availability

Python dependencies were identified from the archived code and documented in [requirements.txt](requirements.txt). Historical package versions and runtime compatibility were not verified. Some original cells reference a managed Colab environment or external services.

Input datasets are excluded. The experiments were not rerun during preparation. Reproduction would require access to the original inputs and environment.

## References and Attribution

Academic project. The corpus is [Amazon Polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity). The archived comparison references OpenAI text-embedding-3-small via its API. Included historical outputs summarize classifier performance and training diagnostics. Individual vectors, word-level projections and review examples are omitted.
