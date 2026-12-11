# Raw Datasets Setup

Place the downloaded dataset files in this directory (`data/raw/`) before running `prepare_data`:

1. **UCI SMS Spam Collection** (5,574 messages: `ham`, `spam`)
   - Download: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
   - Extract and place `SMSSpamCollection` (tab-separated, no header) or `uci_sms_spam.csv` here.

2. **SMS Phishing Dataset** (5,971 messages: `legitimate`, `spam`, `smishing`)
   - Download from Mendeley Data (search ID `0001449541` or via https://datasetcatalog.nlm.nih.gov/dataset?q=0001449541)
   - Place the CSV file here (e.g., `sms_phishing.csv`).

3. **Balanced Spam and Smishing Dataset** (10,191 messages: 3,397 `legitimate`, 3,397 `spam`, 3,397 `smishing`)
   - Download: https://data.mendeley.com/datasets/vmg875v4xs/1
   - Place the CSV file here (e.g., `balanced_spam_smishing.csv`).

> **Note:** `prepare_data` automatically scans all `.csv`, `.tsv`, `.txt`, and `SMSSpamCollection` files in `data/raw/`, normalizes labels to `Legitimate`, `Spam`, and `Scam`, deduplicates by cleaned text (resolving label conflicts with priority `Scam` > `Spam` > `Legitimate`), and writes stratified `data/processed/train.csv` and `data/processed/test.csv`.
