# Raw Datasets Setup

Put these 3 files directly in this folder (`data/raw/`), then run `prepare_data` (see the main
[README](../../README.md)). They are gitignored, so every teammate downloads them once.

| File | Dataset | Messages | Labels |
|---|---|---|---|
| `SMSSpamCollection` | UCI SMS Spam Collection | 5,574 | `ham`, `spam` |
| `Dataset_10191.csv` | Mendeley: Balanced Spam & Smishing | 10,191 | `ham`, `spam`, `smishing` (3,397 each) |
| `Dataset_5971.csv` | Mendeley: SMS Phishing Dataset | 5,971 | `ham`, `spam`, `smishing` |

## 1. UCI SMS Spam Collection (terminal)

Run from the project root:

```bash
curl -L -o /tmp/sms.zip https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
unzip -o /tmp/sms.zip -d data/raw/
```

Page: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>

## 2. Mendeley datasets (browser)

Mendeley blocks `curl`/`wget`, so open these links in a browser. Each one starts the download:

- **`Dataset_10191.csv`**:
  <https://data.mendeley.com/public-files/datasets/vmg875v4xs/files/f167b0a7-c411-45d4-9cbc-ee06c3b42753/file_downloaded>
  (page: <https://data.mendeley.com/datasets/vmg875v4xs/1>)
- **`Dataset_5971.zip`**:
  <https://data.mendeley.com/public-files/datasets/f45bkkt8pr/files/edb361de-918d-469f-9106-e84823830665/file_downloaded>
  (page: <https://data.mendeley.com/datasets/f45bkkt8pr/1>)

Move them here and unzip the second one:

```bash
mv ~/Downloads/Dataset_10191.csv ~/Downloads/Dataset_5971.zip data/raw/
unzip -o data/raw/Dataset_5971.zip -d data/raw/
```

## 3. Check the files (optional)

```bash
sha256sum data/raw/Dataset_10191.csv data/raw/Dataset_5971.zip
```

Expected (published by Mendeley):

```text
68f464b4276d6c7e6967fccadb48e443cf3330dd529bd750ff237db98c33d08e  data/raw/Dataset_10191.csv
9bbf3188fdad81495d8e82825648b9b63b53fc86841a3d26c02629990b233cc3  data/raw/Dataset_5971.zip
```

If a file is only a few KB, or `file data/raw/Dataset_10191.csv` says "HTML document", you saved
Mendeley's "Just a moment…" check page instead of the data. Download it again in a browser.

## What `prepare_data` does with them

It scans every `.csv`, `.tsv`, `.txt`, and `SMSSpamCollection` file here and:

- maps labels to `Legitimate` / `Spam` / `Scam` (`smishing` → `Scam`)
- cleans the text
- removes duplicates (if the same text has different labels, the priority is `Scam` > `Spam` > `Legitimate`)
- writes a stratified 80/20 split to `data/processed/train.csv` and `data/processed/test.csv`

Expected: `Loaded 3 file(s), 21734 raw rows -> 9239 unique rows.`
