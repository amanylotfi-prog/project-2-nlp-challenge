# Project 2 NLP Challenge: Fake or Real News Headlines

This project classifies a news headline as **fake** or **real** for the Ironhack Project 2 NLP Challenge. The model learns from the headline (`title`) only. The article text is used only to identify exact duplicates when creating the data split.

## Key results

| Result | Accuracy |
| --- | ---: |
| Baseline: Bag of Words + stemming, on Dev | 96.26% |
| Fine-tuned MiniLM, epoch 2, on Dev | 98.25% |
| Fine-tuned MiniLM, on the internal Test set | 98.06% |
| Fine-tuned MiniLM macro F1, on the internal Test set | 98.06% |

Bag of Words + stemming was the strongest comparison method before fine-tuning, so it became the baseline. After fine-tuning, MiniLM achieved the highest Dev result and was selected as the final model.

## Dataset

The labelled dataset is `data.csv`. It contains 39,942 headlines with the fields `title`, `text`, `subject`, `date`, and `label`.

| Label | Meaning | Headlines |
| ---: | --- | ---: |
| 0 | Fake | 19,943 |
| 1 | Real | 19,999 |

The challenge file is `validation_data.csv`. It contains 4,956 headlines whose true labels are hidden. Their placeholder label is `2`, which the final model replaces with a prediction of `0` (fake) or `1` (real).

## Workflow

The labelled data was split before training:

| Split | Headlines | Purpose |
| --- | ---: | --- |
| Fit | 23,968 | Train the models |
| Dev | 7,998 | Compare methods and select the epoch |
| Test | 7,976 | Final internal measurement |

This was a grouped split: exact duplicate titles and article bodies were kept in the same part of the split. This reduces leakage from the model memorising a duplicate during training and then meeting the same headline in Dev or Test.

The workflow was:

1. Split the labelled data into Fit, Dev, and Test.
2. Apply light cleaning to each headline: lowercase it and remove links and punctuation.
3. Apply tokenization.
4. Compare the representation methods on Dev.
5. Select the baseline and the final model using Dev.
6. Measure the selected model once on the internal Test set.
7. Predict the hidden challenge headlines and export `predictions.csv`.

## Methods compared

Six ways of representing a headline were compared using the same Logistic Regression classifier (`C = 1.0`, `liblinear`, seed 42). Keeping the classifier fixed meant the comparison focused on the representation method. In this table, the CBOW score is from the matched-settings rerun; the other listed method scores are previously recorded Dev results. The reported Frozen MiniLM scores (92.89% and 91.84% with stopword removal) are from a quantized ONNX run; they do not verify a new run of the optional PyTorch comparison code in the notebook.

| Method | Settings | Best Dev accuracy |
| --- | --- | ---: |
| Bag of Words + stemming | n-grams 1–2, `min_df=2`, max 60,000 features | 96.26% |
| TF-IDF + stemming | n-grams 1–2, `min_df=2`, max 60,000 features, sublinear TF | 95.64% |
| Word2Vec Skip-gram | vector size 100, window 5, `min_count=2`, 10 epochs | 95.39% |
| Word2Vec CBOW + lemmatization | vector size 100, window 5, `min_count=2`, 10 epochs | 93.39% |
| Frozen MiniLM | 384 dimensions, maximum 64 tokens | 92.89% |
| GloVe | 100 dimensions, mean pooling + L2 normalisation | 91.30% |

For frozen MiniLM, MiniLM itself stayed frozen and only the Logistic Regression classifier was trained. Fine-tuned MiniLM was not part of the Logistic Regression comparison path: MiniLM and its own classification head were trained together.

## Cleaning findings

The recorded Dev comparisons show:

- Stemming helped slightly. Bag of Words improved from 96.19% to 96.26%, and TF-IDF improved from 95.60% to 95.64%.
- Lemmatization with Bag of Words also reached 96.26%, the same Dev accuracy as stemming.
- Removing stopwords hurt performance. Bag of Words fell to 94.67%, and frozen MiniLM fell from 92.89% to 91.84%.
- The final MiniLM model therefore used light cleaning only, with no stemming and no stopword removal.

## Final model

The final model is fine-tuned MiniLM with its own classification head. It was trained with a maximum length of 64 tokens, batch size 32, AdamW, learning rate `0.00002`, and seed 42.

Two epochs were tested in the completed CPU run. Epoch 1 reached 97.82% Dev accuracy and epoch 2 reached 98.25%, so epoch 2 was selected. Its Dev error was 1.75%, less than half the baseline error of 3.74%.

The current Colab run saved and successfully reloaded the checkpoint selected on Dev and its matching tokenizer. That completed CPU run produced the Test results and `predictions.csv` reported below.

## Internal Test result and accuracy estimate

On the internal Test set, the selected model classified 7,821 of 7,976 headlines correctly. It made 155 errors: 91 fake headlines were predicted as real, and 64 real headlines were predicted as fake.

- **Internal Test accuracy:** 98.06%
- **Internal Test macro F1:** 98.06%

We use the internal test accuracy of 98.06% from our completed CPU run as a guide to how the model may perform. The actual accuracy on the hidden challenge set is unknown.

## Predictions

The `predictions.csv` file contains 4,956 rows:

| Predicted label | Meaning | Rows |
| ---: | --- | ---: |
| 0 | Fake | 3,085 |
| 1 | Real | 1,871 |

The original file format was preserved. Only the placeholder label `2` was replaced with `0` or `1`, and the export code checks that nothing else changed.

## Repository contents

The repository contains:

```text
.
├── README.md
├── Project-2-NLP-Challenge-CLEAN.ipynb
├── predictions.csv
└── Project-2-Presentation.pptx
```

## How to run

Open the notebook from the public project repository:

[Project 2 NLP Challenge notebook](https://github.com/amanylotfi-prog/project-2-nlp-challenge/blob/main/Project-2-NLP-Challenge-CLEAN.ipynb)

The notebook downloads and verifies `data.csv` and `validation_data.csv` from the course repository. Run the setup cells first, then run the remaining cells in order. The device setting uses CUDA if PyTorch reports it available and otherwise uses CPU. The verified run used CPU, so use a CPU runtime to match the reported results. The completed comparison calls are recorded in the notebook and commented out so that **Run all** does not repeat every comparison experiment. A new training run saves outputs in a separate run folder and does not overwrite the reviewed `predictions.csv` or submit anything to Ironhack.

## Requirements

The notebook uses Python with the following main libraries:

- pandas and NumPy for data handling
- scikit-learn for the comparison models and evaluation
- NLTK for text-cleaning experiments
- Gensim for Word2Vec
- PyTorch and Hugging Face Transformers for MiniLM

The verified run used Google Colab. If you run the notebook locally, install the libraries above and let the setup cells download and verify the course data before running the remaining cells.

## Limitations

- The classifier predicts from the headline only. It does not use the article body, source, date, or external facts as model inputs.
- The internal Test set comes from the same labelled dataset as the Fit and Dev sets, so performance may differ on headlines from another source, period, or writing style.
- Grouping exact duplicates reduces one form of leakage, but near-duplicates and repeated source-specific wording may still make the task easier than classifying completely new headlines.
- Only two fine-tuning epochs were tested, and epoch 2 was selected from those two.
- The accuracy of `predictions.csv` cannot be measured from the file itself because the challenge labels are hidden.

## Team

- Amany Sawaby
