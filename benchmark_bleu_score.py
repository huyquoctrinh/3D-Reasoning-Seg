import evaluate
import argparse
import pandas as pd
from rouge_score import rouge_scorer
from nltk.translate.meteor_score import meteor_score

bleu = evaluate.load("bleu")
meteor = evaluate.load('meteor')



def calculate_rouge_score(reference, hypothesis):
    """
    Calculate the ROUGE score between a reference and a hypothesis.

    Args:
        reference (str): The reference text.
        hypothesis (str): The hypothesis text.

    Returns:
        float: The ROUGE score.
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return scores['rouge1'].fmeasure

 
csv_path = "/home/mamba/ML_project/Testing/Huy/volume_seg/M3D/benchmark.csv"
df = pd.read_csv(csv_path)
list_bleu_scores = []
list_rouge_scores = []
list_meteor_scores = []
for index, row in df.iterrows():
    reference = row['groundtruth']
    hypothesis = row['generated_texts']
    
    # Calculate BLEU score
    bleu_score = bleu.compute(predictions=[hypothesis], references=[[reference]])
    
    # Calculate ROUGE score
    rouge_score = calculate_rouge_score(reference, hypothesis)
    
    meteor_score_value = meteor.compute(predictions=[hypothesis], references=[[reference]])
    # print(f"Index: {index}, BLEU Score: {bleu_score['bleu']:.4f}, ROUGE Score: {rouge_score:.4f}")
    list_bleu_scores.append(bleu_score['bleu'])
    list_meteor_scores.append(meteor_score_value['meteor'])
    list_rouge_scores.append(rouge_score)

print(f"Average BLEU Score: {sum(list_bleu_scores)/len(list_bleu_scores):.4f}")
print(f"Average ROUGE Score: {sum(list_rouge_scores)/len(list_rouge_scores):.4f}")
print(f"Average METEOR Score: {sum(list_meteor_scores)/len(list_meteor_scores):.4f}")