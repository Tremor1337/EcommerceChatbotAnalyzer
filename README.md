# E-Commerce Chatbot Analyzer

A Streamlit application and training/evaluation toolkit for classifying customer-support conversations by issue intent and sentiment with fine-tuned Transformer models.

## Capabilities

- Predicts issue categories such as delivery, returns, verification, and payment
- Classifies customer sentiment
- Shows confidence and top intent probabilities
- Suggests a response or escalation action
- Includes training, evaluation, label-mapping, and model smoke-test scripts

## Run the app

Install the dependencies, place compatible Transformer bundles in `intent_issue_category_model/` and `sentiment_model_binary/`, then run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The trained weight files and customer-conversation dataset are intentionally excluded from this public repository because the weights exceed GitHub's regular file limit and the data contains conversation text and names. Supply authorized, locally stored model/data artifacts when running the project.

## Training and evaluation

The `intent_train.py`, `sentiment_train.py`, `intent_eval.py`, and `sentiment_eval.py` scripts document the fine-tuning and evaluation workflow. They expect a locally supplied dataset at `data/full_customer_data.csv`.

## Responsible use

Use only authorized customer-support data, remove personal information before training, and treat predictions as decision support rather than automated customer action.

## Author

Redwan Ibney Hasan
