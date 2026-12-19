# 20262R0136DATA30400
DATA304 Final Project: Matching reviews to products
Given 5 reviews of one product, return the top 10 product IDs from a 50,000-product catalog (metric: Recall@10).

Method
BM25 over product text (title + store + features + description), query = the 5 reviews concatenated.
Dense retrieval with intfloat/e5-base-v2 (bi-encoder, cosine similarity).
Fine-tuning with learning-to-rank: E5 trained on (reviews, correct product, BM25 hard negative) with a listwise softmax loss (MultipleNegativesRankingLoss, in-batch negatives).
Hybrid: Reciprocal Rank Fusion of the fine-tuned model and BM25 (BM25 weight tuned on a 2,000-query validation split).
Ablation (not used): removing products that appear in train_gold.json from test candidates. It helped on validation but dropped the Kaggle score to 0.34, so test products overlap with training products.
Final submission: sub_hybrid.csv (Kaggle Recall@10 = 0.62).

Random seeds are fixed to 42 for Python, NumPy and PyTorch.

How to reproduce
command line (GPU machine):
git clone https://github.com/<YOUR_GITHUB_ID>/20262R0136DATA30400.git
cd 20262R0136DATA30400
mkdir data   # copy catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt here
             # (or just put project_release.zip in this folder; the notebook unzips it)
bash run.sh
